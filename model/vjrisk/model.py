"""V-JEPA risk-tube model.

    3-frame window (B, 3, 3, 256, 640)
      -> V-JEPA 2.1 encoder (frozen | LoRA | full)            tokens (B, T'=2, 16, 40, C)       C = 768 (ViT-B) / 1024 (ViT-L)
      -> temporal aggregation (attention pooling over T' + last-minus-first motion term)   scene map (B, D, 16, 40), D = 256
      -> object tokens: RoIAlign(scene map, last-frame boxes) + box-track geometry (3 frames)  (B, N=40, D)
      -> 8-horizon query decoder: query(n, k) = object n + horizon k embedding; 2 light decoder layers
         (self-attention over all object x horizon queries, cross-attention to the scene tokens)   (B, N*8, D)
      -> risk-tube head: Linear(D, 1) + sigmoid                (B, N, 8)  == the existing models' 'score_H8'
Object slots / padding / validity mask follow the existing DET model exactly (pad_trackers, mask = x2 + y2 != 0 at the last frame),
so the existing loss, inference and evaluation dumps apply unchanged."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

from .encoder import build_encoder, frames_to_clip
from .lora import apply_lora


def pad_trackers(trackers, n_max, device):
    """identical to Deterministic_Base_Model/model.py pad_trackers: list[B][T] of (n, 4) -> (B, T, n_max, 4), first n_max kept"""
    out = []
    for b in trackers:
        for cur in b:
            cur = cur.to(device)
            cur = cur[:n_max] if cur.shape[0] >= n_max else torch.cat([cur, torch.zeros(n_max - cur.shape[0], 4, device=device, dtype=cur.dtype)])
            out.append(cur)
    return torch.stack(out).view(len(trackers), len(trackers[0]), n_max, 4)


class TemporalAgg(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.score = nn.Linear(c, 1)
        self.proj = nn.Sequential(nn.Linear(2 * c, d), nn.GELU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, z):                       # z (B, T', h, w, C)
        a = torch.softmax(self.score(z), dim=1)
        pooled = (a * z).sum(1)
        motion = z[:, -1] - z[:, 0]
        return self.norm(self.proj(torch.cat([pooled, motion], -1)))      # (B, h, w, D)


class HorizonDecoder(nn.Module):
    def __init__(self, d, n_layers=2, n_heads=8, ff=512, horizons=8, dropout=0.1):
        super().__init__()
        self.h = nn.Parameter(torch.randn(horizons, d) * .02)
        layer = nn.TransformerDecoderLayer(d, n_heads, ff, dropout, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, n_layers)
        self.norm = nn.LayerNorm(d)

    def forward(self, obj, scene, valid):       # obj (B, N, D), scene (B, S, D), valid (B, N)
        B, N, D = obj.shape
        K = self.h.shape[0]
        q = (obj[:, :, None, :] + self.h[None, None]).reshape(B, N * K, D)
        pad = ~valid[:, :, None].expand(B, N, K).reshape(B, N * K)
        pad = pad & ~pad.all(1, keepdim=True)   # a window with no object: keep attention defined (output masked anyway)
        return self.norm(self.dec(q, scene, tgt_key_padding_mask=pad)).reshape(B, N, K, D)


class VJEPARiskTube(nn.Module):
    def __init__(self, backbone='vjepa2_1_vit_base_384', adaptation='frozen', img_hw=(256, 640), rope='interpolate', d=256,
                 num_box=40, horizons=8, dec_layers=2, dec_heads=8, dec_ff=512, roi=4, lora_r=16, lora_alpha=32,
                 lora_targets=('attn.qkv', 'attn.proj'), grad_ckpt=None, pretrained=True):
        super().__init__()
        assert adaptation in ('frozen', 'lora', 'full')
        self.adaptation, self.num_box, self.num_bin, self.img_hw, self.roi = adaptation, num_box, horizons, tuple(img_hw), roi
        if grad_ckpt is None:
            grad_ckpt = adaptation != 'frozen'
        self.encoder, self.enc_info = build_encoder(backbone, img_hw, rope, grad_ckpt and adaptation != 'frozen', pretrained)
        self.lora_modules = []
        if adaptation == 'frozen':
            for p in self.encoder.parameters():
                p.requires_grad = False
        elif adaptation == 'lora':
            self.lora_modules = apply_lora(self.encoder, tuple(lora_targets), lora_r, lora_alpha)
        else:   # full: parameters the video forward never touches (image patch-embed / modality token, the 3 intermediate
            # distillation norms) get no gradient; freeze them so DDP does not need find_unused_parameters
            for n, p in self.encoder.named_parameters():
                if n.startswith(('patch_embed_img.', 'img_mod_embed')) or (n.startswith('norms_block.') and int(n.split('.')[1]) < len(self.encoder.norms_block) - 1):
                    p.requires_grad = False
        c = self.encoder.embed_dim
        self.temporal = TemporalAgg(c, d)
        self.obj_roi = nn.Sequential(nn.Linear(d * roi * roi, d), nn.GELU())
        self.obj_geo = nn.Sequential(nn.Linear(12, d), nn.GELU(), nn.Linear(d, d))
        self.obj_norm = nn.LayerNorm(d)
        self.scene_pos = nn.Parameter(torch.zeros(1, (img_hw[0] // 16) * (img_hw[1] // 16), d))
        nn.init.trunc_normal_(self.scene_pos, std=.02)
        self.glob = nn.Linear(d, d)
        self.decoder = HorizonDecoder(d, dec_layers, dec_heads, dec_ff, horizons)
        self.head = nn.Linear(d, 1)

    def train(self, mode=True):
        super().train(mode)
        if self.adaptation == 'frozen':
            self.encoder.eval()                   # frozen backbone: no dropout / drop-path, deterministic features
        return self

    def encode(self, clip):
        if self.adaptation == 'frozen':
            with torch.no_grad():
                return self.encoder(clip)
        return self.encoder(clip)

    def forward(self, camera_inputs, trackers, device='cuda', return_logits=False):
        """camera_inputs (B, 3, 3, H, W) ImageNet-normalised; trackers list[B][3] of (n, 4) pixel boxes -> {'score_H8': (B, N, 8)}"""
        B, T, _, H, W = camera_inputs.shape
        assert (H, W) == self.img_hw, 'input %s != configured %s (no silent resize)' % ((H, W), self.img_hw)
        tok = self.encode(frames_to_clip(camera_inputs))                       # (B, T'*h*w, C)
        h, w = H // 16, W // 16
        z = tok.reshape(B, -1, h, w, tok.shape[-1])
        scene = self.temporal(z)                                               # (B, h, w, D)
        boxes = pad_trackers(trackers, self.num_box, camera_inputs.device)     # (B, T, N, 4)
        last = boxes[:, -1]
        valid = (last[..., 2] + last[..., 3]) != 0
        rois = torch.cat([torch.arange(B, device=last.device, dtype=last.dtype).repeat_interleave(self.num_box)[:, None], last.reshape(-1, 4)], 1)
        fm = scene.permute(0, 3, 1, 2).contiguous()
        o = roi_align(fm, rois.to(fm.dtype), (self.roi, self.roi), spatial_scale=1 / 16, sampling_ratio=2, aligned=True)
        o = self.obj_roi(o.flatten(1)).reshape(B, self.num_box, -1)
        geo = (boxes / boxes.new_tensor([W, H, W, H])).permute(0, 2, 1, 3).reshape(B, self.num_box, T * 4)
        obj = self.obj_norm(o + self.obj_geo(geo.to(o.dtype)))
        s = scene.reshape(B, h * w, -1) + self.scene_pos
        g = self.glob(s.mean(1, keepdim=True))
        q = self.decoder(obj + g, torch.cat([g, s], 1), valid)                # (B, N, K, D)
        logits = self.head(q).squeeze(-1).float()                              # (B, N, 8)
        score = torch.sigmoid(logits) * valid[..., None].float()
        out = {'score_H8': score}
        if return_logits:
            out['logits'] = logits
        return out


def param_counts(model):
    enc = sum(p.numel() for p in model.encoder.parameters())
    tot = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lora = sum(p.numel() for n, p in model.named_parameters() if 'lora_' in n)
    return dict(encoder=enc, head=tot - enc, total=tot, trainable=tr, lora=lora)
