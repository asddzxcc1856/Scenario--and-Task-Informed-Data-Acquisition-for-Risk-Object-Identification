"""DDP trainer for the V-JEPA risk-tube model (2 GPUs, one process per GPU, NCCL; no FSDP / sharding).
    torchrun --nproc_per_node 2 train.py --config configs/vitb_frozen.yaml --train_root <dir>/ --id <run>
Budget = number of optimizer UPDATES (cfg.updates), identical across data subsets / adaptation modes, as the experiment requires.
Global batch per update = per_gpu_batch_size x grad_accum x world_size.  BF16 autocast, grads / optimizer state in FP32.
Checkpoint every cfg.save_every updates and at the end: trainable weights (+ LoRA), optimizer, scheduler, step, RNG -> exact resume."""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from vjrisk.data import RiskWindows, collate
from vjrisk.loss import risk_tube_loss
from vjrisk.model import VJEPARiskTube, param_counts

HERE = os.path.dirname(os.path.abspath(__file__))


def load_cfg(path, overrides=()):
    cfg = yaml.safe_load(open(path))
    for o in overrides:
        k, v = o.split('=', 1)
        cfg[k] = yaml.safe_load(v)
    return cfg


def build_model(cfg):
    m = cfg['model']
    return VJEPARiskTube(backbone=cfg['backbone'], adaptation=cfg['adaptation'], img_hw=tuple(cfg['input_hw']), rope=m.get('rope', 'interpolate'),
                         d=m.get('d', 256), num_box=m.get('num_box', 40), horizons=cfg['prediction_horizon'], dec_layers=m.get('dec_layers', 2),
                         dec_heads=m.get('dec_heads', 8), dec_ff=m.get('dec_ff', 512), roi=m.get('roi', 4), lora_r=m.get('lora_r', 16),
                         lora_alpha=m.get('lora_alpha', 32), lora_targets=tuple(m.get('lora_targets', ['attn.qkv', 'attn.proj'])),
                         grad_ckpt=cfg.get('grad_checkpointing'))


def build_optim(cfg, model):
    enc, head = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (enc if n.startswith('encoder.') else head).append(p)
    o = cfg['optim']
    groups = [dict(params=head, lr=o['lr_head'])]
    if enc:
        groups.append(dict(params=enc, lr=o['lr_encoder']))
    opt = torch.optim.AdamW(groups, weight_decay=o.get('weight_decay', .05), betas=(.9, .999))
    U, wu = cfg['updates'], o.get('warmup_updates', 0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, wu) if s < wu else .5 * (1 + math.cos(math.pi * (s - wu) / max(1, U - wu))))
    return opt, sched


def trainable_state(model):
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in names or not k.startswith('encoder.')}


def save_ckpt(path, model, opt, sched, step, cfg):
    torch.save(dict(model=trainable_state(model), optimizer=opt.state_dict(), scheduler=sched.state_dict(), step=step, cfg=cfg,
                    rng=dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), numpy=np.random.get_state(), python=random.getstate())),
               path + '.tmp')
    os.replace(path + '.tmp', path)


def load_ckpt(path, model, opt=None, sched=None):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    r = model.load_state_dict(ck['model'], strict=False)
    bad = [k for k in r.missing_keys if not k.startswith('encoder.') or 'lora_' in k]
    assert not bad and not r.unexpected_keys, (bad, r.unexpected_keys)
    if opt is not None:
        opt.load_state_dict(ck['optimizer'])
    if sched is not None:
        sched.load_state_dict(ck['scheduler'])
    return ck


def setup_dist():
    if 'RANK' in os.environ:
        dist.init_process_group('nccl')
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ['LOCAL_RANK'])
    else:
        rank, world, local = 0, 1, 0
    torch.cuda.set_device(local)
    return rank, world, local


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--train_root', required=True)
    ap.add_argument('--id', required=True)
    ap.add_argument('--logdir', default=os.path.join(HERE, 'runs'))
    ap.add_argument('--resume', default=None)
    ap.add_argument('--init_from', default=None, help='weights only (continual training), fresh optimizer')
    ap.add_argument('--set', nargs='*', default=[], help='config overrides key=value')
    a = ap.parse_args()
    cfg = load_cfg(a.config, a.set)
    rank, world, local = setup_dist()
    seed = cfg.get('seed', 0)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    out = os.path.join(a.logdir, a.id)
    os.makedirs(out, exist_ok=True)
    model = build_model(cfg).cuda()
    if a.init_from:
        load_ckpt(a.init_from, model)
    opt, sched = build_optim(cfg, model)
    step = 0
    last = a.resume or (os.path.join(out, 'last.pt') if os.path.exists(os.path.join(out, 'last.pt')) else None)
    if last:
        ck = load_ckpt(last, model, opt, sched)
        step = ck['step']
    ddp = DDP(model, device_ids=[local], find_unused_parameters=False) if world > 1 else model
    ds = RiskWindows(a.train_root)
    sampler = DistributedSampler(ds, world, rank, shuffle=True, seed=seed) if world > 1 else None
    dl = DataLoader(ds, batch_size=cfg['per_gpu_batch_size'], sampler=sampler, shuffle=sampler is None, num_workers=cfg.get('num_workers', 6),
                    pin_memory=True, collate_fn=collate, drop_last=True, persistent_workers=True, prefetch_factor=4)
    acc, U, nb = cfg['grad_accum'], cfg['updates'], model.num_box
    amp = torch.bfloat16 if cfg.get('precision', 'bf16') == 'bf16' else torch.float16
    tb = SummaryWriter(out) if rank == 0 else None
    if rank == 0:
        json.dump(dict(cfg=cfg, params=param_counts(model), windows=len(ds), world=world, enc=model.enc_info, lora=model.lora_modules),
                  open(os.path.join(out, 'run.json'), 'w'), indent=1)
    epoch, micro, t0 = step * acc * cfg['per_gpu_batch_size'] * world // max(1, len(ds)), 0, time.time()
    ddp.train()
    while step < U:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in dl:
            x = batch['front_imgs'].cuda(non_blocking=True)
            sync = (micro + 1) % acc == 0
            ctx = ddp.no_sync() if (world > 1 and not sync) else torch.autocast('cuda', enabled=False)
            with ctx:
                with torch.autocast('cuda', dtype=amp):
                    o = ddp(x, batch['all_objs_bbs'])
                loss = risk_tube_loss(o['score_H8'], batch, nb) / acc
                loss.backward()
            micro += 1
            if not sync:
                continue
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg['optim'].get('clip', 1.0))
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if rank == 0 and step % cfg.get('log_every', 20) == 0:
                dt = time.time() - t0
                tb.add_scalar('train/loss', loss.item() * acc, step)
                tb.add_scalar('train/lr_head', opt.param_groups[0]['lr'], step)
                tb.add_scalar('perf/updates_per_s', cfg.get('log_every', 20) / dt, step)
                tb.add_scalar('perf/peak_mem_GB', torch.cuda.max_memory_allocated() / 2**30, step)
                t0 = time.time()
            if rank == 0 and (step % cfg.get('save_every', 1000) == 0 or step == U):
                save_ckpt(os.path.join(out, 'last.pt'), model, opt, sched, step, cfg)
            if step >= U:
                break
        epoch += 1
    if rank == 0:
        save_ckpt(os.path.join(out, 'step%d.pt' % step), model, opt, sched, step, cfg)
        tb.close()
    if world > 1:
        dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    main()
