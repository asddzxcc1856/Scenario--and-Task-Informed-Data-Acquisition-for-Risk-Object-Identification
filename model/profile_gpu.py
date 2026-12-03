"""Mandatory GPU profiling (hardware spec 11-26, section 6), on real windows, DDP on both GPUs:
  1 one-batch forward   2 one-batch backward   3 peak VRAM per GPU (allocated / reserved / peak)   4 GPU utilisation (nvidia-smi sampling)
  5 throughput (iteration time, samples/s, incl. optimizer steps every grad_accum)   6 checkpoint save + resume (outputs identical)
  + LoRA: adapter gradients reach the intended modules (B after the first backward, A after one update), base weights stay frozen.
Shared machine: each process caps itself with torch.cuda.set_per_process_memory_fraction(free - margin) so a test can only OOM itself.
    torchrun --nproc_per_node 2 profile_gpu.py --config configs/vitb_frozen.yaml [--set per_gpu_batch_size=2] -> profiling/<name>.json"""
import argparse
import json
import os
import subprocess
import threading
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from train import build_model, build_optim, load_cfg, load_ckpt, save_ckpt, setup_dist
from vjrisk.data import RiskWindows, collate
from vjrisk.loss import risk_tube_loss
from vjrisk.model import param_counts

HERE = os.path.dirname(os.path.abspath(__file__))
GB = 2 ** 30


def smi(stop, gpu, out):
    while not stop.is_set():
        try:
            u = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits']).decode().split(',')
            out.append((int(u[0]), int(u[1])))
        except Exception:
            pass
        time.sleep(.5)


def mem():
    return dict(allocated_GB=torch.cuda.memory_allocated() / GB, reserved_GB=torch.cuda.memory_reserved() / GB,
                peak_allocated_GB=torch.cuda.max_memory_allocated() / GB, peak_reserved_GB=torch.cuda.max_memory_reserved() / GB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--root', default=os.path.join(HERE, 'profiling', 'root') + '/')
    ap.add_argument('--iters', type=int, default=24)
    ap.add_argument('--margin_gb', type=float, default=1.5)
    ap.add_argument('--set', nargs='*', default=[])
    a = ap.parse_args()
    cfg = load_cfg(a.config, a.set)
    rank, world, local = setup_dist()
    free, total = torch.cuda.mem_get_info()
    frac = max(.05, min(1.0, (free - a.margin_gb * GB) / total))
    torch.cuda.set_per_process_memory_fraction(frac)
    torch.manual_seed(0)
    R = dict(config=os.path.basename(a.config), overrides=a.set, gpu=torch.cuda.get_device_name(), world=world, cap_GB=frac * total / GB,
             free_at_start_GB=free / GB, per_gpu_batch_size=cfg['per_gpu_batch_size'], grad_accum=cfg['grad_accum'], input_hw=cfg['input_hw'],
             input_frames=cfg['input_frames'], horizon=cfg['prediction_horizon'], precision=cfg['precision'])
    try:
        model = build_model(cfg).cuda()
        R['params'] = param_counts(model)
        R['lora_modules'] = len(model.lora_modules)
        opt, sched = build_optim(cfg, model)
        ddp = DDP(model, device_ids=[local]) if world > 1 else model
        ds = RiskWindows(a.root)
        dl = DataLoader(torch.utils.data.Subset(ds, list(range(rank, len(ds), world))), batch_size=cfg['per_gpu_batch_size'], shuffle=False,
                        num_workers=4, pin_memory=True, collate_fn=collate, drop_last=True)
        batches = []
        for b in dl:
            batches.append(b)
            if len(batches) >= a.iters + 4:
                break
        amp = torch.bfloat16
        nb = model.num_box
        b0 = batches[0]
        x0 = b0['front_imgs'].cuda(non_blocking=True)
        R['input_shape'] = list(x0.shape)
        # 1 forward
        torch.cuda.reset_peak_memory_stats()
        ddp.train()
        with torch.autocast('cuda', dtype=amp):
            o = ddp(x0, b0['all_objs_bbs'])
        R['output_shape'] = list(o['score_H8'].shape)
        torch.cuda.synchronize()
        R['forward'] = mem()
        # 2 backward
        loss = risk_tube_loss(o['score_H8'], b0, nb)
        loss.backward()
        torch.cuda.synchronize()
        R['forward_backward'] = mem()
        R['loss0'] = loss.item()
        if model.adaptation == 'lora':
            gA = [p.grad is not None and p.grad.abs().sum().item() > 0 for n, p in model.named_parameters() if n.endswith('lora_A')]
            gB = [p.grad is not None and p.grad.abs().sum().item() > 0 for n, p in model.named_parameters() if n.endswith('lora_B')]
            base_grad = [n for n, p in model.encoder.named_parameters() if 'lora_' not in n and p.grad is not None]
            w_before = {n: p.detach().clone() for n, p in model.encoder.named_parameters() if 'lora_' not in n and n.endswith('qkv.base.weight')}
            opt.step(); opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=amp):
                o = ddp(x0, b0['all_objs_bbs'])
            risk_tube_loss(o['score_H8'], b0, nb).backward()
            gA2 = [p.grad is not None and p.grad.abs().sum().item() > 0 for n, p in model.named_parameters() if n.endswith('lora_A')]
            R['lora_check'] = dict(modules=len(gB), B_grad_nonzero_first_backward=sum(gB), A_grad_nonzero_first_backward=sum(gA),
                                   A_grad_nonzero_after_one_update=sum(gA2), base_params_with_grad=len(base_grad),
                                   base_weights_unchanged=all(torch.equal(w_before[n], p) for n, p in model.encoder.named_parameters() if n in w_before))
            opt.zero_grad(set_to_none=True)
        else:
            opt.zero_grad(set_to_none=True)
        # 3-5 timed training loop (micro-batches, optimizer step every grad_accum, DDP sync on the last micro-batch)
        torch.cuda.reset_peak_memory_stats()
        stop, util = threading.Event(), []
        th = threading.Thread(target=smi, args=(stop, local, util), daemon=True)
        th.start()
        times = []
        acc = cfg['grad_accum']
        for i, b in enumerate(batches[1:a.iters + 1]):
            torch.cuda.synchronize()
            t = time.time()
            x = b['front_imgs'].cuda(non_blocking=True)
            sync = (i + 1) % acc == 0
            cm = ddp.no_sync() if (world > 1 and not sync) else torch.autocast('cuda', enabled=False)
            with cm:
                with torch.autocast('cuda', dtype=amp):
                    o = ddp(x, b['all_objs_bbs'])
                risk_tube_loss(o['score_H8'], b, nb).div(acc).backward()
            if sync:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            times.append(time.time() - t)
        stop.set(); th.join()
        tt = times[2:]
        it = sum(tt) / len(tt)
        R['train_loop'] = dict(mem(), iter_time_s=it, samples_per_s_per_gpu=cfg['per_gpu_batch_size'] / it,
                               samples_per_s_total=cfg['per_gpu_batch_size'] * world / it, updates_per_s=1 / (it * acc), iters=len(tt),
                               gpu_util_mean=(sum(u for u, _ in util) / len(util)) if util else None,
                               gpu_mem_used_smi_max_GB=(max(m for _, m in util) / 1024) if util else None)
        # 6 save + resume
        if world > 1:
            dist.barrier()
        ck = os.path.join(HERE, 'profiling', 'ckpt_%s_%d.pt' % (os.path.basename(a.config)[:-5], rank))
        step = 7
        save_ckpt(ck, model, opt, sched, step, cfg)
        model.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=amp):
            ref = model(x0, b0['all_objs_bbs'])['score_H8'].float()
        m2 = build_model(cfg).cuda()
        o2, s2 = build_optim(cfg, m2)
        c2 = load_ckpt(ck, m2, o2, s2)
        m2.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=amp):
            out2 = m2(x0, b0['all_objs_bbs'])['score_H8'].float()
        R['save_resume'] = dict(ckpt_MB=os.path.getsize(ck) / 2**20, step_restored=c2['step'] == step, max_abs_output_diff=(ref - out2).abs().max().item(),
                                optimizer_state_tensors=sum(len(v) for v in o2.state_dict()['state'].values()),
                                scheduler_last_epoch=s2.last_epoch == sched.last_epoch)
        os.remove(ck)
        R['status'] = 'ok'
    except torch.cuda.OutOfMemoryError as e:
        R['status'] = 'OOM'
        R['error'] = str(e).split('\n')[0][:300]
        R['at_oom'] = mem()
    R['peak_target_ok'] = R.get('train_loop', {}).get('peak_reserved_GB', 99) < 21.0
    allr = [None] * world
    if world > 1:
        dist.all_gather_object(allr, R)
    else:
        allr = [R]
    if rank == 0:
        os.makedirs(os.path.join(HERE, 'profiling'), exist_ok=True)
        name = os.path.basename(a.config)[:-5] + ''.join('_' + s.replace('=', '') for s in a.set)
        json.dump(allr, open(os.path.join(HERE, 'profiling', name + '.json'), 'w'), indent=1)
        print(json.dumps({k: allr[0].get(k) for k in ('status', 'input_shape', 'output_shape')}), flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
