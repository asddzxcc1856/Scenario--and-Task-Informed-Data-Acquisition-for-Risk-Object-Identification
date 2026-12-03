"""Minimal LoRA for the V-JEPA encoder (no peft dependency, so the adapted modules are explicit and checkable).
W x + (alpha / r) B A x, A ~ kaiming, B = 0 (the adapted model equals the pretrained one at step 0).
Note: with B = 0, dL/dA = 0 on the very first backward by construction; dL/dB != 0.  After one optimizer step both are non-zero —
the sanity test checks exactly that."""
import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=32, dropout=0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r, self.scale = r, alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scale


def apply_lora(encoder, targets=('attn.qkv', 'attn.proj'), r=16, alpha=32, dropout=0.0):
    """replace every nn.Linear whose qualified name ends with one of `targets`; returns the list of replaced names"""
    for p in encoder.parameters():
        p.requires_grad = False
    done = []
    for name, mod in list(encoder.named_modules()):
        for cname, child in list(mod.named_children()):
            full = (name + '.' if name else '') + cname
            if isinstance(child, nn.Linear) and any(full.endswith(t) for t in targets):
                setattr(mod, cname, LoRALinear(child, r, alpha, dropout))
                done.append(full)
    return done


def lora_state(model):
    return {k: v for k, v in model.state_dict().items() if 'lora_' in k}
