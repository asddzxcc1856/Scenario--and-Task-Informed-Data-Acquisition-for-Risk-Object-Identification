"""V-JEPA 2.1 video encoder for risk-tube prediction.

Built exactly as the official hub entry (third_party/vjepa2/src/hub/backbones.py, _make_vjepa2_1_model) builds the encoder, but
loaded from a local checkpoint file and with the driving-image size instead of the square pre-training crop:
  * vjepa2_1_vit_base_384  -> vit_base,  ckpt vjepa2_1_vitb_dist_vitG_384.pt, key 'ema_encoder'
  * vjepa2_1_vit_large_384 -> vit_large, ckpt vjepa2_1_vitl_dist_vitG_384.pt, key 'ema_encoder'
RoPE positions (no learned pos-embed), so a 256 x 640 frame is used as is: 16 x 40 patches, no resize, no aspect change.
rope: 'interpolate' (official setting, interpolate_rope=True: row / column indices rescaled to the 16-patch pre-training grid)
      'native' (interpolate_rope=False: raw patch indices; the 40 columns extend past the 16 seen in pre-training)
Temporal: tubelet 2.  The existing pipeline gives 3 frames per window; the first frame is repeated -> 4 frames -> 2 temporal tokens
          [(f1, f1), (f2, f3)], so no input frame is dropped and the newest pair (f2, f3) forms its own tubelet.
"""
import os
import sys

import torch
import torch.nn as nn

VJ = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'third_party', 'vjepa2')
CKPT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'checkpoints')
BACKBONES = {
    'vjepa2_1_vit_base_384': ('vit_base', 'vjepa2_1_vitb_dist_vitG_384.pt', 'ema_encoder'),
    'vjepa2_1_vit_large_384': ('vit_large', 'vjepa2_1_vitl_dist_vitG_384.pt', 'ema_encoder'),
}


def _clean(sd):
    return {k.replace('module.', '').replace('backbone.', ''): v for k, v in sd.items()}


def build_encoder(name, img_hw=(256, 640), rope='interpolate', grad_ckpt=False, pretrained=True):
    if VJ not in sys.path:
        sys.path.insert(0, VJ)
    from app.vjepa_2_1.models import vision_transformer as vit
    arch, fn, key = BACKBONES[name]
    enc = vit.__dict__[arch](
        patch_size=16, img_size=tuple(img_hw), num_frames=64, tubelet_size=2, use_sdpa=True, use_silu=False, wide_silu=True,
        uniform_power=False, use_rope=True, img_temporal_dim_size=1, interpolate_rope=(rope == 'interpolate'),
        use_activation_checkpointing=grad_ckpt)
    info = dict(name=name, arch=arch, checkpoint=None, missing=[], unexpected=[])
    if pretrained:
        path = os.path.join(CKPT_DIR, fn)
        sd = torch.load(path, map_location='cpu', weights_only=False)
        r = enc.load_state_dict(_clean(sd[key]), strict=True)
        info.update(checkpoint=path, key=key, missing=list(r.missing_keys), unexpected=list(r.unexpected_keys))
    return enc, info


def frames_to_clip(x):
    """(B, 3, C, H, W) windows from the existing dataset -> (B, C, 4, H, W): first frame repeated (tubelet 2)"""
    assert x.shape[1] == 3, 'expects the existing 3-frame windows'
    x = torch.cat([x[:, :1], x], 1)
    return x.permute(0, 2, 1, 3, 4).contiguous()
