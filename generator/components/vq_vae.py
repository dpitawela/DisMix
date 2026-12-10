import torch
import torch.nn as nn
import torch.nn.functional as F

from .vqvae_enc import Encoder
from .vqvae_dec import Decoder
from .quantizer import Quantizer, ConditionalQuantizer    

class VQ_VAE_COND(nn.Module):
    def __init__(self, numClasses):
        super().__init__()
        self.encoder = Encoder()
        
        # Quantization
        self.nord_quantizer = Quantizer(codebook_size=16384, emb_dim=4)
        self.ord_quantizer = ConditionalQuantizer(codebook_size=512, emb_dim=4, label_dim=numClasses)
        # End Quantization
        
        self.decoder = Decoder()

    def encode(self, x):
        return self.encoder(x)

    def decode(self, x):
        return self.decoder(x)

    def forward(self, x, class_label):
        enc_out = self.encode(x)
        nord_dec_in, nord_quant_losses, _, nord_z = self.nord_quantizer(enc_out)
        ord_dec_in, ord_quant_losses, _, ord_z = self.ord_quantizer(enc_out, class_label)

        dec_out = self.decode(nord_dec_in + ord_dec_in)
        return dec_out, (nord_dec_in, ord_dec_in), (nord_z, ord_z), (nord_quant_losses, ord_quant_losses)