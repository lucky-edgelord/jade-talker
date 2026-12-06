"""FeatherTalk visual-model trainer: multi-GPU (DDP), mixed precision, zero data-loader.

Same losses and weights as the repo's train.py (pixel L1, mouth L1, temporal, VGG
perceptual, mouth gradient) and the same sampling (adjacent frame pairs, one shared
random reference frame), but:
  * the whole dataset lives on each GPU as uint8 and batches are built by indexing
    (the original spends most of its time JPEG-decoding and cropping on 4 Kaggle CPUs);
  * fp16 autocast on the T4 tensor cores (losses still computed in fp32);
  * DistributedDataParallel across every visible GPU (torchrun);
  * crash-safe atomic checkpoints, auto-resume and a wall-clock budget.

  torchrun --nproc_per_node=2 train_ddp.py --data data/person --feats data/person/aud_int8.npy ...
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ft_core as C  # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16, help="frame PAIRS per GPU per step")
    ap.add_argument("--lr", type=float, default=1e-3, help="for one GPU; scaled by sqrt(#GPUs)")
    ap.add_argument("--holdout_frames", type=int, default=0, help="last N frames never trained on")
    ap.add_argument("--save_every", type=int, default=5)
    ap.add_argument("--keep_snapshots", type=int, default=3)
    ap.add_argument("--max_hours", type=float, default=11.0)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--channels_last", type=int, default=0)
    ap.add_argument("--compile", type=int, default=0)
    ap.add_argument("--resume", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calib_samples", type=int, default=240)
    # loss weights: repo defaults
    ap.add_argument("--mouth_weight", type=float, default=4.0)
    ap.add_argument("--temporal_weight", type=float, default=0.5)
    ap.add_argument("--temporal_mouth_weight", type=float, default=4.0)
    ap.add_argument("--perceptual_weight", type=float, default=0.01)
    ap.add_argument("--mouth_gradient_weight", type=float, default=0.5)
    ap.add_argument("--temporal_lowpass_kernel", type=int, default=5)
    return ap.parse_args()


def main():
    a = parse()
    C.add_repo(a.repo)
    from train import PerceptualLoss, mouth_gradient_loss, mouth_l1_loss, temporal_delta_losses

    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    cuda = torch.cuda.is_available()
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    dev = torch.device(f"cuda:{local}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(dev)
        torch.backends.cudnn.benchmark = True
    main_proc = rank == 0
    log = (lambda *s: print(*s, flush=True)) if main_proc else (lambda *s: None)
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed + rank)

    # ---------------------------------------------------------------- data, on the GPU
    cache = np.load(os.path.join(a.data, "cache.npz"))
    feats = np.load(a.feats).astype(np.float32)
    n = min(len(cache["inner"]), len(feats))
    n_train = n - a.holdout_frames
    if n_train < 50:
        raise SystemExit(f"only {n_train} trainable frames; need a longer video or a smaller holdout")
    inner = torch.from_numpy(cache["inner"][:n]).permute(0, 3, 1, 2).contiguous().to(dev)        # uint8
    rois = torch.from_numpy(cache["rois"][:n]).long().to(dev)
    fdt = torch.float16 if cuda else torch.float32
    featsP = torch.from_numpy(np.pad(feats[:n], ((C.HALF_WINDOW, C.HALF_WINDOW), (0, 0), (0, 0)))).to(dev, fdt)
    D = feats.shape[-1]
    y1, y2, x1, x2 = C.mouth_fill_rect()
    keep = torch.ones(1, 1, 1, C.IMAGE, C.IMAGE, device=dev)
    keep[..., y1:y2, x1:x2] = 0
    ar = torch.arange(2 * C.HALF_WINDOW, device=dev)
    lin = torch.arange(C.IMAGE, device=dev)
    pairs = n_train - 1
    mem = (inner.numel() + featsP.numel() * featsP.element_size()) / 2**20
    log(f"[train] {world} x {torch.cuda.get_device_name(dev) if cuda else 'CPU'} | frames {n} "
        f"(train {n_train}, holdout {a.holdout_frames}) | dataset on device: {mem:.0f} MB")

    def make_batch(idx):
        B = idx.shape[0]
        t = torch.stack([idx, idx + 1], 1)                                   # [B,2] adjacent frames
        ref = torch.randint(0, n_train, (B,), device=dev)                    # one shared reference
        tgt = inner[t].float().div_(255)                                     # [B,2,3,H,W]
        refi = inner[ref].float().div_(255)[:, None].expand(-1, 2, -1, -1, -1)
        imgs = torch.cat([refi, tgt * keep], 2)                              # [B,2,6,H,W]
        aud = featsP[t[..., None] + ar].reshape(B, 2, 4 * C.HALF_WINDOW, D)  # [B,2,40,D]
        r = rois[t]
        my = (lin >= r[..., 1, None]) & (lin < r[..., 3, None])
        mx = (lin >= r[..., 0, None]) & (lin < r[..., 2, None])
        mm = (my[..., :, None] & mx[..., None, :]).float()[:, :, None]       # [B,2,1,H,W]
        return imgs, tgt, aud, mm

    # ---------------------------------------------------------------- model
    net = C.build_visual_model(D).to(dev)
    if a.channels_last:
        net = net.to(memory_format=torch.channels_last)
    lr = a.lr * math.sqrt(world)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(a.amp and cuda))
    start_epoch = 0
    last = os.path.join(a.out, "last.pth")
    if a.resume and os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        start_epoch = ck["epoch"] + 1
        log(f"[train] resumed from {last} at epoch {start_epoch}")
    if world > 1:
        net = nn.parallel.DistributedDataParallel(net, device_ids=[local] if cuda else None)
    raw = net.module if world > 1 else net
    fwd = torch.compile(net) if a.compile else net

    if main_proc:                        # VGG19 download once, before the other ranks touch it
        perceptual = PerceptualLoss(nn.MSELoss(), dev)
    if world > 1:
        dist.barrier()
    if not main_proc:
        perceptual = PerceptualLoss(nn.MSELoss(), dev)
    l1 = nn.L1Loss()

    steps = pairs // (a.batch * world)
    if steps == 0:
        raise SystemExit("batch too large for this video; lower --batch")
    log(f"[train] {steps} steps/epoch, {a.batch * world} pairs/step ({2 * a.batch * world} frames), "
        f"lr {lr:.2e}, amp {bool(a.amp and cuda)}, epochs {start_epoch}->{a.epochs}")

    def save(epoch):
        C.save_ckpt(last, raw, opt, scaler, epoch)
        if (epoch + 1) % a.save_every == 0 or epoch == a.epochs - 1:
            C.save_ckpt(os.path.join(a.out, f"epoch_{epoch:04d}.pth"), raw, epoch=epoch)
            snaps = sorted(f for f in os.listdir(a.out) if f.startswith("epoch_"))
            for f in snaps[:-a.keep_snapshots]:
                os.remove(os.path.join(a.out, f))
            preview(epoch)

    @torch.no_grad()
    def preview(epoch):
        raw.eval()
        idx = torch.linspace(0, pairs - 1, 4, device=dev).long()
        imgs, tgt, aud, _ = make_batch(idx)
        p = raw(imgs[:, 0], aud[:, 0].float())
        top = torch.cat(list(p), 2)
        bot = torch.cat(list(tgt[:, 0]), 2)
        grid = (torch.cat([top, bot], 1).permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(a.out, "preview_latest.jpg"), grid)
        raw.train()

    t_start = time.time()
    stop = torch.zeros(1, device=dev)
    epoch = start_epoch - 1
    for epoch in range(start_epoch, a.epochs):
        raw.train()
        g = torch.Generator(device="cpu").manual_seed(a.seed * 100003 + epoch)
        perm = torch.randperm(pairs, generator=g)[rank::world][: steps * a.batch].to(dev)
        t_ep = time.time()
        acc = torch.zeros(7, device=dev)
        for s in range(steps):
            imgs, tgt, aud, mm = make_batch(perm[s * a.batch:(s + 1) * a.batch])
            B = imgs.shape[0]
            fi = imgs.reshape(2 * B, 6, C.IMAGE, C.IMAGE)
            if a.channels_last:
                fi = fi.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=bool(a.amp and cuda)):
                fp = fwd(fi, aud.reshape(2 * B, 4 * C.HALF_WINDOW, D).float())
            fp = fp.float()
            fl = tgt.reshape(2 * B, 3, C.IMAGE, C.IMAGE)
            fm = mm.reshape(2 * B, 1, C.IMAGE, C.IMAGE)
            preds = fp.reshape(B, 2, 3, C.IMAGE, C.IMAGE)
            lp = l1(fp, fl)
            lm = mouth_l1_loss(fp, fl, fm)
            lt, ltm = temporal_delta_losses(preds, tgt, mm, l1, lowpass_kernel=a.temporal_lowpass_kernel)
            with torch.autocast("cuda", dtype=torch.float16, enabled=bool(a.amp and cuda)):
                lper = perceptual(fp, fl).float()
            lg = mouth_gradient_loss(fp, fl, fm)
            loss = (lp + a.mouth_weight * lm + a.temporal_weight * lt + a.temporal_mouth_weight * ltm
                    + a.perceptual_weight * lper + a.mouth_gradient_weight * lg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            acc += torch.stack([loss, lp, lm, lt, ltm, lper, lg]).detach()
        if world > 1:
            dist.all_reduce(acc)
        acc = (acc / (steps * world)).tolist()
        el = time.time() - t_start
        done = epoch + 1 - start_epoch
        eta = el / done * (a.epochs - epoch - 1)
        log(f"[train] epoch {epoch + 1:4d}/{a.epochs}  loss {acc[0]:.4f} (full {acc[1]:.4f} mouth {acc[2]:.4f} "
            f"temp {acc[3]:.4f}/{acc[4]:.4f} percep {acc[5]:.3f} grad {acc[6]:.4f})  "
            f"{time.time() - t_ep:.1f}s/epoch  eta {eta / 3600:.2f} h")
        if main_proc:
            save(epoch)
            if el / 3600 > a.max_hours:
                stop.fill_(1)
                log(f"[train] time budget of {a.max_hours} h reached: saved and stopping early")
        if world > 1:
            dist.all_reduce(stop)
        if stop.item() > 0:
            break

    if main_proc:
        if epoch >= start_epoch:
            C.save_ckpt(last, raw, opt, scaler, epoch)
        # calibration + check set for LiteRT int8 (75% calibrate, 25% verify inside the exporter)
        raw.eval()
        rs = np.random.RandomState(123)
        idx = np.sort(rs.choice(n - 1, min(a.calib_samples, n - 1), replace=False))
        ref = rs.randint(0, n_train, len(idx))
        img = torch.cat([inner[torch.from_numpy(ref).to(dev)],
                         (inner[torch.from_numpy(idx).to(dev)].float() * keep[0]).byte()], 1)
        aud = C.audio_windows(feats[:n], idx)
        np.savez(os.path.join(a.out, "vis_calib.npz"), img=img.cpu().numpy(), aud=aud.astype(np.float32))
        log(f"[train] finished. checkpoint: {last}")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
