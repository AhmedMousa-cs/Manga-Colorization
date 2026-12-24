"""Model definitions mirrored from the project notebooks.

Architectures:
- UNet generator (~31.0M parameters) for Pix2Pix.
- PatchGAN discriminator (~2.8M parameters).
- Plain Encoder-Decoder Autoencoder (~5.5M parameters) baseline.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional as F


class UNet(nn.Module):
    """UNet generator with four downsampling blocks and skip connections."""

    def __init__(self, in_channels=3, out_channels=3, features=(64, 128, 256, 512)):
        super().__init__()
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        for idx, feature in enumerate(features):
            self.encoder.append(
                self.double_conv(in_channels if idx == 0 else features[idx - 1], feature)
            )

        self.bottleneck = self.double_conv(features[-1], features[-1] * 2)

        for feature in reversed(features):
            self.decoder.append(nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2))
            self.decoder.append(self.double_conv(feature * 2, feature))

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    @staticmethod
    def double_conv(in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):
        skip_connections = []
        for down in self.encoder:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        skip_connections = skip_connections[::-1]
        for idx in range(0, len(self.decoder), 2):
            x = self.decoder[idx](x)
            skip_conn = skip_connections[idx // 2]
            if x.shape != skip_conn.shape:
                x = F.interpolate(x, size=skip_conn.shape[2:], mode="bilinear", align_corners=False)
            x = self.decoder[idx + 1](torch.cat((skip_conn, x), dim=1))

        return torch.tanh(self.final_conv(x))


class PatchGANDiscriminator(nn.Module):
    """PatchGAN conditioned on the B&W input (6 channels: B&W + color)."""

    def __init__(self, in_channels=6, ndf=64):
        super().__init__()

        def block(in_filters, out_filters, normalization=True):
            layers = [nn.Conv2d(in_filters, out_filters, kernel_size=4, stride=2, padding=1)]
            if normalization:
                layers.append(nn.BatchNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(in_channels, ndf, normalization=False),
            *block(ndf, ndf * 2),
            *block(ndf * 2, ndf * 4),
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=1, padding=1),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, img_bw, img_color):
        return self.model(torch.cat((img_bw, img_color), dim=1))


class Encoder(nn.Module):
    """Autoencoder encoder: stride-2 convolutions 3 -> 512 (no skip connections)."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.encoder(x)


class Decoder(nn.Module):
    """Autoencoder decoder: transposed convolutions 512 -> 3 with Tanh output."""

    def __init__(self):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.decoder(x)


class Autoencoder(nn.Module):
    """Plain encoder-decoder baseline trained with L1 loss only."""

    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def forward(self, x):
        return self.decoder(self.encoder(x))


MODEL_TYPES = {
    "pix2pix": "Pix2Pix (UNet)",
    "autoencoder": "Autoencoder Baseline",
}


def build_model(model_type: str, device=None) -> nn.Module:
    """Create a generator/autoencoder for ``model_type`` ('pix2pix' or 'autoencoder')."""
    key = model_type.lower()
    if key in ("pix2pix", "unet", "pix2pix (unet)"):
        model = UNet()
    elif key in ("autoencoder", "autoencoder baseline"):
        model = Autoencoder()
    else:
        raise ValueError(f"Unknown model type: {model_type!r}")
    if device is not None:
        model = model.to(device)
    return model


def build_discriminator(device=None) -> PatchGANDiscriminator:
    discriminator = PatchGANDiscriminator(in_channels=6)
    if device is not None:
        discriminator = discriminator.to(device)
    return discriminator


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
