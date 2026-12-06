"""Parts shared by both U-Nets (Project.md 4): the convolution block, the encoder (Dong et al., 2023, Fig. 4) and the
output head, plus the factory that builds a model by name.

Every model returns a LIST of outputs, each (batch, 1 + n_classes, 128, 128): channel 0 is the standardised biomass, the
others are class logits. The attention U-Net returns one output, UNet++ three (deep supervision). The LAST output of the
list is the prediction.
"""
import sys
from pathlib import Path

import torch.nn as nn

HERE = Path(__file__).resolve().parent
for sub in ("attention_unet", "nested_unet"):                       # one folder per model
    if str(HERE / sub) not in sys.path:
        sys.path.insert(0, str(HERE / sub))


def conv_block(n_in, n_out):
    """Two 3x3 convolutions, each followed by batch normalisation and ReLU."""
    return nn.Sequential(nn.Conv2d(n_in, n_out, 3, padding=1, bias=False), nn.BatchNorm2d(n_out), nn.ReLU(inplace=True),
                         nn.Conv2d(n_out, n_out, 3, padding=1, bias=False), nn.BatchNorm2d(n_out), nn.ReLU(inplace=True))


class Encoder(nn.Module):
    """One conv_block per level with 2x2 max pooling between levels. Returns the feature map of every level."""

    def __init__(self, in_channels, channels):
        super().__init__()
        self.blocks = nn.ModuleList(conv_block(i, o) for i, o in zip([in_channels] + list(channels[:-1]), channels))
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        feats = []
        for level, block in enumerate(self.blocks):
            x = block(x if level == 0 else self.pool(x))
            feats.append(x)
        return feats


def up_conv(n_in, n_out):
    """2x2 up-convolution: doubles height and width."""
    return nn.ConvTranspose2d(n_in, n_out, 2, stride=2)


def head(n_in, n_classes):
    return nn.Conv2d(n_in, 1 + n_classes, 1)


def init_weights(model):
    """He (Kaiming) normal initialisation of every convolution; training starts from scratch (no pretrained weights)."""
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return model


def build(name, in_channels, channels, n_classes):
    if name == "attention_unet":
        import attention_unet
        model = attention_unet.AttentionUNet(in_channels, channels, n_classes)
    elif name == "nested_unet":
        import nested_unet
        model = nested_unet.NestedUNet(in_channels, channels, n_classes)
    else:
        raise ValueError(f"unknown model '{name}' (attention_unet or nested_unet)")
    return init_weights(model)
