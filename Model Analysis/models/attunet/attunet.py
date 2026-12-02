"""Attention U-Net (Dong et al., 2023): the shared plain encoder and an additive attention gate on every skip connection.

Attention gate (their Eqs. 4-6 and Fig. 5; gate after Oktay et al., 2018):
    q = psi( relu( W_x x + W_g g ) ),   a = sigmoid(q),   output = x * a
x = skip features of a level, g = the deeper decoder features BEFORE upsampling (half the size of x). All convolutions
are 1x1. The paper does not say how the two sizes are matched or how many inner channels there are; chosen here:
x is averaged over 2x2 pixels (stride 2) before W_x, the weights a are upsampled (bilinear) back to the size of x, and
the inner channels are half the skip channels. The gated skip is concatenated with the upsampled decoder features.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from unet_blocks import Encoder, conv_block, head, up_conv


class AttentionGate(nn.Module):
    def __init__(self, x_channels, g_channels, inner=None):
        super().__init__()
        inner = inner or x_channels // 2
        self.w_x = nn.Conv2d(x_channels, inner, 1)
        self.w_g = nn.Conv2d(g_channels, inner, 1)
        self.psi = nn.Conv2d(inner, 1, 1)

    def weights(self, x, g):
        """Attention weights in (0, 1), one per pixel of x."""
        q = self.psi(F.relu(self.w_x(F.avg_pool2d(x, 2)) + self.w_g(g)))
        return F.interpolate(torch.sigmoid(q), size=x.shape[2:], mode="bilinear", align_corners=False)

    def forward(self, x, g):
        return x * self.weights(x, g)


class AttentionUNet(nn.Module):
    def __init__(self, in_channels, channels, n_classes):
        super().__init__()
        c = list(channels)
        self.encoder = Encoder(in_channels, c)
        levels = range(len(c) - 1)
        self.gates = nn.ModuleList(AttentionGate(c[i], c[i + 1]) for i in levels)
        self.ups = nn.ModuleList(up_conv(c[i + 1], c[i]) for i in levels)
        self.decoder = nn.ModuleList(conv_block(2 * c[i], c[i]) for i in levels)
        self.head = head(c[0], n_classes)

    def forward(self, x):
        feats = self.encoder(x)
        d = feats[-1]
        for i in reversed(range(len(feats) - 1)):
            skip = self.gates[i](feats[i], d)                    # gating signal: d before upsampling
            d = self.decoder[i](torch.cat([skip, self.ups[i](d)], 1))
        return [self.head(d)]
