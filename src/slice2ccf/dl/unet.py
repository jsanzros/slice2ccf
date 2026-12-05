"""Plain 2D U-Net (nnU-Net style: conv-InstanceNorm-LeakyReLU x2 per stage, strided-conv downsampling,
transposed-conv upsampling). 7 stages for 512 px inputs: 512 -> 8 px at the bottom."""
import torch
import torch.nn as nn


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout, stride=1):
        super().__init__(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.InstanceNorm2d(cout, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.InstanceNorm2d(cout, affine=True),
            nn.LeakyReLU(0.01, inplace=True))


class UNet(nn.Module):
    def __init__(self, in_ch=1, n_classes=37, feats=(32, 64, 128, 256, 320, 320, 320)):
        super().__init__()
        self.feats = tuple(feats)
        self.enc = nn.ModuleList()
        c = in_ch
        for i, f in enumerate(feats):
            self.enc.append(ConvBlock(c, f, stride=1 if i == 0 else 2))
            c = f
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(len(feats) - 1, 0, -1):
            self.up.append(nn.ConvTranspose2d(feats[i], feats[i - 1], 2, 2, bias=False))
            self.dec.append(ConvBlock(2 * feats[i - 1], feats[i - 1]))
        self.head = nn.Conv2d(feats[0], n_classes, 1)

    def forward(self, x):
        skips = []
        for e in self.enc:
            x = e(x)
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = up(x)
            x = dec(torch.cat([x, skips.pop()], 1))
        return self.head(x)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
