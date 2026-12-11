'''
adapted from: https://github.com/dome272/VQGAN-pytorch/blob/main/discriminator.py
'''
import torch
import torch.nn as nn


class MultiTaskPatchDisc(nn.Module):
    """Discriminate real from generated image patches and predict ordinal thresholds."""

    def __init__(self, 
                 num_classes,
                 im_channels=3,
                 conv_channels=[64, 128, 256],
                 kernels=[4, 4, 4, 4],
                 strides=[2, 2, 2, 1],
                 paddings=[1, 1, 1, 1]):
        super().__init__()
        num_classes = num_classes - 1
        activation = nn.LeakyReLU(0.2)
        layers_dim = [im_channels] + conv_channels

        # Shared feature extractor (same as patch disc)
        self.encoder = nn.Sequential(*[
            nn.Sequential(
                nn.Conv2d(layers_dim[i], layers_dim[i + 1],
                          kernel_size=kernels[i],
                          stride=strides[i],
                          padding=paddings[i],
                          bias=False if i != 0 else True),
                nn.GroupNorm(32, num_channels=layers_dim[i + 1]) if i != 0 else nn.Identity(),
                activation
            )
            for i in range(len(conv_channels))
        ])

        # Patch-based real/fake head
        self.real_fake_head = nn.Conv2d(conv_channels[-1], 1, kernel_size=4, stride=1, padding=1)

        # Class prediction head (global pooled)
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(output_size=(1, 1)),
            nn.Flatten(start_dim=1),
            nn.Linear(conv_channels[-1], 256),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        feat = self.encoder(x)                   # Shared features (B, C, H, W)
        real_fake = self.real_fake_head(feat)    # Patch-level logits (B, 1, H', W')
        class_logits = self.cls_head(feat)     # Global class logits (B, num_classes)
        return real_fake, class_logits
