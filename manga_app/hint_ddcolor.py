"""Hint-conditioned DDColor-artistic wrapper (``HintDDColor``).

The fine-tuned model in this project starts from the pretrained artistic DDColor
(`piddnad/DDColor-models`, Apache-2.0; see ``manga_app/ddcolor/ATTRIBUTION.md``)
and adds two zero-initialised hint paths:

- ``HintStemConv``: a 4-channel hint convolution concatenated to the ConvNeXt
  patch-embed input (so the hint can steer the encoder/decoder features);
- ``hint_shortcut``: a 1x1 convolution that maps ``[hint_ab * mask, mask]`` at
  full resolution directly to Lab ``ab`` and is added to the decoder output
  (so even a single dab can copy its colour into the prediction).

Input/output contract (matches training and the Kaggle evaluation):
- ``gray_rgb``: ``(B, 3, H, W)`` neutral grayscale rendered as sRGB from the
  input's CIELAB L channel (``a = b = 0``), values in ``[0, 1]``;
- ``hint``: optional ``(B, 4, H, W)`` tensor laid out like ``HintUNet``:
  ``hint_rgb * mask`` (hint RGB in ``[-1, 1]``, zero where unpainted) followed by
  the binary mask in ``[0, 1]``. ``None`` means automatic colorization;
- returns predicted Lab ``ab`` ``(B, 2, H, W)``. Use :func:`rgb_to_lab` and
  :func:`lab_to_rgb` to go between sRGB ``[0, 1]`` and Lab.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .ddcolor.model import DDColor

IMGNET_MEAN = (0.485, 0.456, 0.406)
IMGNET_STD = (0.229, 0.224, 0.225)


def rgb_to_lab(rgb):
    """sRGB [0,1] (B,3,H,W) -> L (B,1,H,W) in 0..100 and ab (B,2,H,W)."""
    rgb = rgb.clamp(0.0, 1.0)
    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
    X = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    Y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    Z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b
    d = 6.0 / 29.0
    eps = 1e-12

    def f(t):
        return torch.where(t > d ** 3, torch.clamp(t, min=eps) ** (1.0 / 3.0), t / (3 * d * d) + 4.0 / 29.0)

    fx = f(X / 0.95047)
    fy = f(Y / 1.0)
    fz = f(Z / 1.08883)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    bb = 200.0 * (fy - fz)
    return L, torch.cat([a, bb], dim=1)


def lab_to_rgb(L, ab):
    """L (B,1,H,W) in 0..100 and ab (B,2,H,W) -> sRGB [0,1] (B,3,H,W)."""
    fy = (L + 16.0) / 116.0
    a = ab[:, 0:1]
    b = ab[:, 1:2]
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    d = 6.0 / 29.0

    def fi(t):
        return torch.where(t > d, t ** 3, 3 * d * d * (t - 4.0 / 29.0))

    X = 0.95047 * fi(fx)
    Y = 1.0 * fi(fy)
    Z = 1.08883 * fi(fz)
    r = 3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z
    g = -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z
    bl = 0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z
    lin = torch.cat([r, g, bl], dim=1).clamp(min=0.0, max=1.0)
    srgb = torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * torch.pow(lin.clamp(min=1e-12), 1.0 / 2.4) - 0.055)
    return srgb.clamp(0.0, 1.0)


class HintStemConv(nn.Module):
    """ConvNeXt patch stem: pretrained 3-channel conv + zero-init 4-channel hint conv."""

    def __init__(self, base_conv: nn.Conv2d, hint_channels: int = 4):
        super().__init__()
        self.base_conv = base_conv
        self.hint_conv = nn.Conv2d(
            hint_channels, base_conv.out_channels,
            kernel_size=base_conv.kernel_size, stride=base_conv.stride,
            padding=base_conv.padding, bias=False,
        )
        nn.init.zeros_(self.hint_conv.weight)

    def forward(self, x):
        return self.base_conv(x[:, :3]) + self.hint_conv(x[:, 3:])


class HintDDColor(nn.Module):
    """DDColor-artistic with optional hints injected through the patch stem."""

    accepts_hints = True
    is_lab_colorizer = True
    display_name = "HintDDColor (DDColor-artistic)"

    def __init__(self, input_size=512, num_queries=100, dec_layers=9, hint_channels=4):
        super().__init__()
        self.base = DDColor(
            encoder_name="convnext-l",
            decoder_name="MultiScaleColorDecoder",
            num_input_channels=3,
            input_size=[input_size, input_size],
            nf=512,
            num_output_channels=2,
            last_norm="Spectral",
            do_normalize=False,
            num_queries=num_queries,
            num_scales=3,
            dec_layers=dec_layers,
        )
        stem = self.base.encoder.arch.downsample_layers[0][0]
        self.base.encoder.arch.downsample_layers[0][0] = HintStemConv(stem, hint_channels=hint_channels)
        # Direct zero-initialised hint-to-ab shortcut at full resolution: ab += W * [hint_ab*mask, mask].
        # At init W=0 so the model is exactly the pretrained DDColor; training teaches it to copy hint colors.
        self.hint_shortcut = nn.Conv2d(hint_channels - 1, 2, kernel_size=1, bias=False)
        nn.init.zeros_(self.hint_shortcut.weight)
        self.register_buffer("mean", torch.tensor(IMGNET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMGNET_STD).view(1, 3, 1, 1))

    def load_pretrained(self, weights_path):
        """Load pretrained ``ddcolor_artistic.pth`` weights (for fine-tuning from scratch)."""
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "params" in state:
            state = state["params"]
        prefix = "encoder.arch.downsample_layers.0.0."
        remapped = {}
        for key, value in state.items():
            if key.startswith(prefix):
                remapped[prefix + "base_conv." + key[len(prefix):]] = value
            else:
                remapped[key] = value
        missing, unexpected = self.base.load_state_dict(remapped, strict=False)
        print("pretrained load: missing", len(missing), "unexpected", len(unexpected))
        print("  missing sample:", missing[:5])
        print("  unexpected sample:", unexpected[:5])
        return missing, unexpected

    def forward(self, gray_rgb, hint=None):
        """gray_rgb: (B,3,H,W) in [0,1] (Lab L with a=b=0 rendered as sRGB).
        hint: (B,4,H,W) = [hint_rgb * mask, mask] (hint_rgb in [-1,1]) or None.
        Returns predicted ab (B,2,H,W) in Lab units.
        """
        if hint is None:
            hint = torch.zeros(gray_rgb.size(0), 4, gray_rgb.size(2), gray_rgb.size(3),
                               device=gray_rgb.device, dtype=gray_rgb.dtype)
        x3 = (gray_rgb - self.mean) / self.std
        x7 = torch.cat([x3, hint], dim=1)
        self.base.encoder(x7)
        out_feat = self.base.decoder()
        coarse = torch.cat([out_feat, x3], dim=1)
        ab = self.base.refine_net(coarse)
        if self.hint_shortcut is not None:
            h01 = (hint[:, :3] * 0.5 + 0.5).clamp(0.0, 1.0)
            _, hab = rgb_to_lab(h01)
            hmask = hint[:, 3:4]
            ab = ab + self.hint_shortcut(torch.cat([hab * hmask, hmask], dim=1))
        return ab
