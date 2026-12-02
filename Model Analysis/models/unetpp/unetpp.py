"""UNet++ (Z. Zhou et al., 2018) on the shared plain encoder, with deep supervision.

Node X(i, j): level i (0 = full resolution), column j. Column 0 is the encoder. Every other node receives all earlier
nodes of its level, X(i, 0) .. X(i, j-1), together with the upsampled node below, X(i+1, j-1), and applies a conv block:
    X(i, j) = block( concat[ X(i,0), ..., X(i,j-1), up(X(i+1,j-1)) ] )
Deep supervision: the top-row nodes X(0,1), X(0,2), X(0,3) each have their own output head. All three are trained with
the same loss (averaged); the prediction is the LAST one, X(0,3).
"""
import torch
import torch.nn as nn

from unet_blocks import Encoder, conv_block, head, up_conv


class UNetPlusPlus(nn.Module):
    def __init__(self, in_channels, channels, n_classes):
        super().__init__()
        c = list(channels)
        self.depth = len(c)
        self.encoder = Encoder(in_channels, c)
        nodes = [(i, j) for j in range(1, self.depth) for i in range(self.depth - j)]
        self.ups = nn.ModuleDict({f"{i}_{j}": up_conv(c[i + 1], c[i]) for i, j in nodes})
        self.blocks = nn.ModuleDict({f"{i}_{j}": conv_block((j + 1) * c[i], c[i]) for i, j in nodes})
        self.heads = nn.ModuleList(head(c[0], n_classes) for _ in range(1, self.depth))

    def forward(self, x):
        node = {(i, 0): f for i, f in enumerate(self.encoder(x))}
        for j in range(1, self.depth):
            for i in range(self.depth - j):
                inputs = [node[i, k] for k in range(j)] + [self.ups[f"{i}_{j}"](node[i + 1, j - 1])]
                node[i, j] = self.blocks[f"{i}_{j}"](torch.cat(inputs, 1))
        return [self.heads[j - 1](node[0, j]) for j in range(1, self.depth)]
