"""Model definitions mirrored from the project notebooks.

Architectures:
- UNet generator (~31.0M parameters) for Pix2Pix.
- HintUNet: 7-channel hint-guided UNet (Pix2Pix + color hints).
- PatchGAN discriminator (~2.8M parameters).
- Plain Encoder-Decoder Autoencoder (~5.5M parameters) baseline.
- HintDDColor: fine-tuned DDColor-artistic (ConvNeXt-L + transformer decoder,
  ~227M parameters, see ``manga_app/hint_ddcolor.py``).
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


class HintUNet(UNet):
    """UNet generator conditioned on optional user color hints.

    Inputs:
    - ``x``: grayscale image replicated to RGB, shape ``(B, 3, H, W)`` in ``[-1, 1]``.
    - ``hint``: optional ``(B, 4, H, W)`` tensor with hint RGB in ``[-1, 1]``
      (zero where unpainted) followed by a 1-channel mask in ``[0, 1]``.

    The first convolution has 7 input channels. When initialized from a normal
    (3-channel) UNet checkpoint, the new hint channels start at zero so the
    model initially behaves exactly like the automatic generator; fine-tuning
    teaches it to follow the hint colors.
    """

    accepts_hints = True

    def __init__(self, features=(64, 128, 256, 512)):
        super().__init__(in_channels=7, out_channels=3, features=features)

    def forward(self, x, hint=None):
        if hint is None:
            hint = torch.zeros(
                x.size(0), 4, x.size(2), x.size(3), dtype=x.dtype, device=x.device
            )
        return super().forward(torch.cat((x, hint), dim=1))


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
    "hintddcolor": "HintDDColor (DDColor-artistic)",
    "autoencoder": "Autoencoder Baseline",
}


def build_model(model_type: str, device=None) -> nn.Module:
    """Create a generator/autoencoder for ``model_type``.

    Supported: ``pix2pix`` (UNet), ``pix2pix_hint`` / ``hintunet`` (7-channel
    HintUNet), ``hintddcolor`` / ``ddcolor`` (HintDDColor) and ``autoencoder``.
    """
    key = model_type.lower()
    if key in ("pix2pix", "unet", "pix2pix (unet)"):
        model = UNet()
    elif key in ("pix2pix_hint", "hint", "hintunet", "pix2pix (hints)"):
        model = HintUNet()
    elif key in ("hintddcolor", "hint_ddcolor", "ddcolor", "hintddcolor (ddcolor-artistic)"):
        from .hint_ddcolor import HintDDColor

        model = HintDDColor(input_size=256)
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
