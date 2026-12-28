# DDColor attribution

The Python files in this folder are a self-contained copy of the model code from
[`piddnad/DDColor`](https://github.com/piddnad/DDColor), licensed under the
**Apache License 2.0** (see [`LICENSE`](LICENSE)).

- Upstream commit: `2adb63f2656ac41cbdf7b894cddd94121a3faf13`
- Files copied: `convnext.py`, `model.py`, `position_encoding.py`,
  `transformer.py`, `transformer_utils.py`, `unet.py`
- Local modifications: imports changed from `ddcolor_local.*` to relative
  imports (`from .unet import ...`) so the code lives inside `manga_app/ddcolor`.
  `convnext.py` keeps its original Meta Platforms copyright header and ships a
  pure-PyTorch fallback for the optional `timm` helpers.

The fine-tuned **HintDDColor** checkpoint in this project adds a hint stem and
shortcut on top of the pretrained `ddcolor_artistic.pth` weights from
[`piddnad/DDColor-models`](https://huggingface.co/piddnad/DDColor-models)
(revision `e9e7b527709c8aeb2f5e1bf701e72fd468a13baa`, Apache-2.0). The wrapper
that adds the hint conditioning lives in [`manga_app/hint_ddcolor.py`](../hint_ddcolor.py).
