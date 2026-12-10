import torch
import torch.nn as nn
import torch.nn.functional as F

class ResnetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, use_shortcut=True):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_channels, eps=1e-6, affine=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, out_channels, eps=1e-6, affine=True)
        self.dropout = nn.Dropout(0.0)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.use_shortcut = use_shortcut and in_channels != out_channels
        if self.use_shortcut:
            self.nin_shortcut = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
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
        q = self.q(h).reshape(B, C, -1).permute(0, 2, 1)
        k = self.k(h).reshape(B, C, -1)
        v = self.v(h).reshape(B, C, -1).permute(0, 2, 1)

        attn = torch.bmm(q, k)
        attn = F.softmax(attn / C**0.5, dim=2)

        h = torch.bmm(attn, v).permute(0, 2, 1).reshape(B, C, H, W)
        return x + self.proj_out(h)

class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x):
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

class DownBlock(nn.Module):
    def __init__(self, blocks, attn_blocks=None, downsample=None):
        super().__init__()
        self.block = nn.ModuleList(blocks)
        self.attn = nn.ModuleList(attn_blocks or [])
        self.downsample = downsample

    def forward(self, x):
        for blk in self.block:
            x = blk(x)
        for attn in self.attn:
            x = attn(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(3, 128, 3, padding=1)

        self.down = nn.ModuleList([
            DownBlock(
                blocks=[ResnetBlock(128, 128), ResnetBlock(128, 128)],
                attn_blocks=[],
                downsample=Downsample(128)
            ),
            DownBlock(
                blocks=[ResnetBlock(128, 256, use_shortcut=True), ResnetBlock(256, 256)],
                attn_blocks=[],
                downsample=Downsample(256)
            ),
            DownBlock(
                blocks=[ResnetBlock(256, 256), ResnetBlock(256, 256)],
                attn_blocks=[],
                downsample=Downsample(256)
            ),
            DownBlock(
                blocks=[ResnetBlock(256, 512, use_shortcut=True), ResnetBlock(512, 512)],
                attn_blocks=[AttnBlock(512), AttnBlock(512)]
            )
        ])

        self.mid = MidBlock()

        self.norm_out = nn.GroupNorm(32, 512, eps=1e-6, affine=True)
        self.conv_out = nn.Conv2d(512, 4, 3, padding=1)

    def forward(self, x):
        x = self.conv_in(x)
        for down_block in self.down:
            x = down_block(x)
        x = self.mid(x)
        x = self.conv_out(F.silu(self.norm_out(x)))
        return x
