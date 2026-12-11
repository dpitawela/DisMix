import torch
import torch.nn as nn
import torch.nn.functional as F

class Quantizer(nn.Module):
    """Map encoder features to nearest codebook entries using vector quantization."""

    def __init__(self, codebook_size, emb_dim):
        super().__init__()

        self.pre_quant_conv = nn.Conv2d(4, 4, kernel_size=1)
        self.z = nn.Embedding(codebook_size, emb_dim) # K, C
        self.post_quant_conv = nn.Conv2d(4, 4, kernel_size=1)

    def forward(self, x):
        """Return quantized features, VQ losses, codebook indices, and embeddings."""
        # pre-quant
        x = self.pre_quant_conv(x)
        B, C, H, W = x.shape
        
        # B, C, H, W -> B, H, W, C -> B, H*W,C
        x = x.permute(0, 2, 3, 1).reshape(B, H*W, C)

        # Find nearest codebook vector(z)
        # dist between (x: B, H*W, C) and (expanded z: B, K, C) -> (B, H*W, K)
        dist = torch.cdist(x, self.z.weight.unsqueeze(0).expand(B, -1, -1))
        min_encoding_indices = torch.argmin(dist, dim=-1) # (B, H*W)

        # Replace encoder output with nearest codebook
        # quant_out -> B, H*W, C
        quant_out = self.z.weight[min_encoding_indices]
        
        # calculating losses
        commmitment_loss = torch.mean((quant_out.detach() - x) ** 2)
        codebook_loss = torch.mean((quant_out - x.detach()) ** 2)
        quantize_losses = {
            'codebook_loss': codebook_loss,
            'commitment_loss': commmitment_loss
        }
        # Straight through estimation
        decoder_out = x + (quant_out - x).detach()
        
        # decoder_out -> B, C, H, W, min_encodding -> B,H,W
        decoder_out = decoder_out.reshape((B, H, W, C)).permute(0, 3, 1, 2)
        min_encoding_indices = min_encoding_indices.reshape(B, H, W)

        # post_quant
        decoder_out = self.post_quant_conv(decoder_out)

        # return -> output to decoder, quant losss, min dist. indices, replaced codebooks (z)
        return decoder_out, quantize_losses, min_encoding_indices, quant_out.reshape((B, H, W, C)).permute(0, 3, 1, 2)
    

class ConditionalQuantizer(nn.Module):
    """Quantize encoder features with codebook selection conditioned on labels.

    The label embedding is added to each spatial feature and used to gate it.
    The conditioned features score codebook entries with a softmax over their
    dot products; the highest-scoring entry is selected for each location.
    A straight-through estimator preserves the hard selection while allowing
    gradients to flow through the soft attention during training.
    """

    def __init__(self, codebook_size, emb_dim, label_dim):
        super().__init__()
        self.codebook_size = codebook_size
        self.emb_dim = emb_dim

        self.pre_quant_conv = nn.Conv2d(4, emb_dim, kernel_size=1)
        self.codebook = nn.Embedding(codebook_size, emb_dim)    # K, C
        self.post_quant_conv = nn.Conv2d(emb_dim, 4, kernel_size=1)

        self.label_proj = nn.Linear(label_dim-1, emb_dim) # -1 because of progressive labels
        self.gate_layer = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.Sigmoid()
        )

    def forward(self, x, label):
        """
        Args:
            x: (B, C, H, W)
            label: (B,) long — grade labels
        Returns:
            decoder_out: (B, C, H, W)
            quantize_losses: dict
            indices: (B, H, W)
            quant_out: (B, C, H, W)
        """
        B, C, H, W = x.shape
        x = self.pre_quant_conv(x)                            # (B, C, H, W)
        x_flat = x.permute(0, 2, 3, 1).reshape(B, H * W, C)  # (B, HW, C)

        # Label projection
        label_e = self.label_proj(label)        # (B, C)
        label_e = label_e.unsqueeze(1).expand(B, H * W, C)  # (B, HW, C)

        # Conditioning
        # Additive conditioning
        x_flat = x_flat + label_e                      # (B, HW, C)

        # Gated attention conditioning
        gate = torch.sigmoid(self.gate_layer(label_e)) # (B, HW, C)
        x_flat = x_flat * gate                         
        # conditioning end

        # Attention calculation
        q = x_flat
        k = self.codebook.weight                       # (K, C)

        # Attention logits and soft attention
        attn_logits = torch.matmul(q, k.T)                   # (B, HW, K)
        attn_soft = F.softmax(attn_logits, dim=-1)           # (B, HW, K)

        # Hard one-hot attention via argmax
        indices = torch.argmax(attn_soft, dim=-1)            # (B, HW)
        one_hot = F.one_hot(indices, num_classes=self.codebook_size).type_as(attn_soft)

        # STE: preserve hard selection but allow gradient flow
        attn_final = (one_hot - attn_soft).detach() + attn_soft     # (B, HW, K)

        # Compute quantized output via hard attention
        quant_out = torch.matmul(attn_final, self.codebook.weight)  # (B, HW, D)

        # Compute VQ losses
        commitment_loss = torch.mean((quant_out.detach() - x_flat) ** 2)
        codebook_loss = torch.mean((quant_out - x_flat.detach()) ** 2)

        quantize_losses = {
            'commitment_loss': commitment_loss,
            'codebook_loss': codebook_loss
        }

        # STE backprop trick
        st_quant = x_flat + (quant_out - x_flat).detach()           # (B, HW, C)
        st_quant = st_quant.view(B, H, W, -1).permute(0, 3, 1, 2)   # (B, C, H, W)

        quant_out = quant_out.view(B, H, W, -1).permute(0, 3, 1, 2) # (B, C, H, W)
        indices = indices.view(B, H, W)

        decoder_out = self.post_quant_conv(st_quant)                # (B, C, H, W)
        return decoder_out, quantize_losses, indices, quant_out
