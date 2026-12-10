import torch
import torch.nn as nn
import torch.nn.functional as F

class ResnetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0, use_shortcut=True):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_channels, eps=1e-6, affine=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, out_channels, eps=1e-6, affine=True)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.use_shortcut = use_shortcut and (in_channels != out_channels)
        if self.use_shortcut:
            self.nin_shortcut = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.dropout(F.silu(self.norm2(h)))
        h = self.conv2(h)
        if self.use_shortcut:
            x = self.nin_shortcut(x)
        return x + h

class AttnBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels, eps=1e-6, affine=True)
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.proj_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        q = self.q(h).reshape(B, C, -1)
        k = self.k(h).reshape(B, C, -1)
        v = self.v(h).reshape(B, C, -1)
        attn = torch.softmax(torch.bmm(q.permute(0, 2, 1), k) / C**0.5, dim=-1)
        out = torch.bmm(v, attn.permute(0, 2, 1)).reshape(B, C, H, W)
        return x + self.proj_out(out)

class Upsample(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x)

class MidBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.block_1 = ResnetBlock(512, 512)
        self.attn_1 = AttnBlock(512)
        self.block_2 = ResnetBlock(512, 512)
    
    def forward(self, x):
        x = self.block_1(x)
        x = self.attn_1(x)
        x = self.block_2(x)
        return x

class UpBlock(nn.Module):
    def __init__(self, blocks, attn_blocks=None, upsample=None):
        super().__init__()
        self.block = nn.ModuleList(blocks)
        self.attn = nn.ModuleList(attn_blocks or [])
        self.upsample = upsample

    def forward(self, x):
        for blk in self.block:
            x = blk(x)
        for attn in self.attn:
            x = attn(x)
        if self.upsample is not None:
            x = self.upsample(x)
        return x

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(4, 512, kernel_size=3, stride=1, padding=1)

        self.mid = MidBlock()

        self.up = nn.ModuleList([
            UpBlock(
                blocks=[ResnetBlock(256, 128, use_shortcut=True), ResnetBlock(128, 128), ResnetBlock(128, 128)]
            ),
            UpBlock(
                blocks=[ResnetBlock(256, 256),  ResnetBlock(256, 256),  ResnetBlock(256, 256)],
                upsample=Upsample(256)
            ),
            UpBlock(
                blocks=[ResnetBlock(512, 256, use_shortcut=True), ResnetBlock(256, 256), ResnetBlock(256, 256)],
                upsample=Upsample(256)
            ),
            UpBlock(
                blocks=[ResnetBlock(512, 512), ResnetBlock(512, 512), ResnetBlock(512, 512)],
                attn_blocks=[AttnBlock(512), AttnBlock(512), AttnBlock(512)],
                upsample=Upsample(512)
            )
        ])

        self.norm_out = nn.GroupNorm(32, 128, eps=1e-6, affine=True)
        self.conv_out = nn.Conv2d(128, 3, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = self.conv_in(x)
        x = self.mid(x)
        for up_block in reversed(self.up):
            x = up_block(x)
        x = F.silu(self.norm_out(x))
        x = F.tanh(self.conv_out(x))
        return x
