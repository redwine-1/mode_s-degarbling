"""
Shared trainer for every separation model.

    python train.py --model incgru
    python train.py --model sepreformer --resume
    python train.py --model incgru --resume --from-best     # weights only, fresh optimizer

Model + hyper-parameters come from configs/<model>.yaml; a few CLI flags override them.
<model> is a config name: its `model.name` picks the models/<name>/ package, so several
configs can share one model (e.g. convtasnet and convtasnet_l4 both build models/convtasnet/).
Loss: negative complex SI-SDR with PIT (losses.py), same for all models.
Outputs go to checkpoints/<model>/: best.pt, latest.pt, training_log.csv, config.yaml.
"""
import argparse
import csv
import time
import warnings
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

import config
from data import make_loaders
from losses import neg_si_sdr_loss
from models import build_model

warnings.filterwarnings("ignore", category=FutureWarning)
torch.backends.cudnn.benchmark = True


# ------------------------------------------------------------------ setup helpers
def load_config(args):
    with open(config.ROOT / "configs" / f"{args.model}.yaml") as f:
        cfg = yaml.safe_load(f)
    t = cfg["train"]
    overrides = {"epochs": args.epochs, "batch_size": args.batch_size,
                 "samples_per_epoch": args.samples_per_epoch, "val_samples": args.val_samples,
                 "amp": args.amp, "pit": False if args.fixed_order else None}
    t.update({k: v for k, v in overrides.items() if v is not None})
    if args.lr is not None:
        t["optimizer"]["lr"] = args.lr
    return cfg


def build_optimizer(params, cfg):
    cfg = dict(cfg)
    name = cfg.pop("name")
    return {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[name](params, **cfg)


def build_scheduler(optimizer, cfg):
    cfg = dict(cfg)
    name = cfg.pop("name")
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", **cfg)
    if name == "cosine_restarts":
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, **cfg)
    raise ValueError(f"Unknown scheduler '{name}'")


def unwrap(model):
    """The original module if the model was wrapped by torch.compile."""
    return getattr(model, "_orig_mod", model)


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best_val_loss, cfg, global_step):
    torch.save({"epoch": epoch, "best_val_loss": best_val_loss, "config": cfg,
                "global_step": global_step,
                "model_state_dict": unwrap(model).state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict()}, path)


def load_checkpoint(path, model, optimizer, scheduler, scaler, device, weights_only):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    unwrap(model).load_state_dict(ckpt["model_state_dict"])
    global_step = 0                                   # fresh optimizer -> warm up again
    if not weights_only:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        # checkpoints saved before this change have no counter: treat them as past warmup
        global_step = ckpt.get("global_step", 10**12)
    return ckpt["epoch"], ckpt["best_val_loss"], global_step


# ------------------------------------------------------------------ train / validate
def run_epoch(model, loader, device, optimizer=None, scaler=None, use_amp=False,
              clip_norm=5.0, pit=True, desc="",
              global_step=0, warmup_steps=0, base_lr=None):
    """One pass over `loader`. Trains if an optimizer is given, otherwise evaluates.
    Returns (mean loss, global_step)."""
    training = optimizer is not None
    model.train(training)
    total, n = 0.0, 0

    pbar = tqdm(loader, desc=desc, dynamic_ncols=True)
    for mixture, targets in pbar:
        mixture = mixture.to(device, non_blocking=True)            # complex64 (B, T)
        targets = targets.to(device, non_blocking=True)            # complex64 (B, 2, T)

        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, enabled=use_amp):
                est = model(mixture)                               # complex64 (B, 2, T)
            loss, _ = neg_si_sdr_loss(est, targets, pit=pit)       # outside autocast, fp32

        if training:
            # linear warmup: lr goes from base_lr/warmup_steps up to base_lr
            if global_step < warmup_steps:
                for g in optimizer.param_groups:
                    g["lr"] = base_lr * (global_step + 1) / warmup_steps
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            scaler.step(optimizer)
            scaler.update()
            global_step += 1

        total += loss.item()
        n += 1
        pbar.set_postfix(loss=f"{total / n:.4f}", si_sdr=f"{-total / n:.2f}dB",
                         lr=f"{optimizer.param_groups[0]['lr']:.1e}" if training else "")
    return total / n, global_step


def train(args):
    cfg = load_config(args)
    t = cfg["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = t["amp"] and device.type == "cuda"

    model = build_model(cfg["model"]["name"], **cfg["model"]["params"]).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.model} | params: {n_params:,} | device: {device} | AMP: {use_amp} | "
          f"batch size: {t['batch_size']} | lr: {t['optimizer']['lr']}")

    optimizer = build_optimizer(model.parameters(), t["optimizer"])
    scheduler = build_scheduler(optimizer, t["scheduler"])
    plateau = t["scheduler"]["name"] == "plateau"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    warmup_steps = t.get("warmup", {}).get("steps", 0)     # 0 = no warmup (Ind-CGRU)
    base_lr = t["optimizer"]["lr"]                         # already includes a --lr override
    global_step = 0

    ckpt_dir = Path(args.checkpoint_dir or config.CHECKPOINT_DIR / args.model)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    with open(ckpt_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    start_epoch, best_val_loss = 0, float("inf")
    if args.resume:
        path = ckpt_dir / ("best.pt" if args.from_best else "latest.pt")
        if path.exists():
            last_epoch, best_val_loss, global_step = load_checkpoint(
                path, model, optimizer, scheduler, scaler, device, weights_only=args.from_best)
            start_epoch = last_epoch + 1
            print(f"Resumed from {path.name} (epoch {last_epoch}), best val loss {best_val_loss:.4f}")
        else:
            print(f"No checkpoint at {path}, starting from scratch")

    if args.compile:
        model = torch.compile(model)

    train_loader, val_loader = make_loaders(
        t["batch_size"], args.data_root, args.num_workers, device.type == "cuda",
        t["samples_per_epoch"], t["val_samples"])

    log_file = ckpt_dir / "training_log.csv"
    if not (args.resume and log_file.exists()):
        with open(log_file, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "lr", "train_loss", "val_loss", "val_si_sdr_db", "time_s"])

    bad_epochs = 0
    for epoch in range(start_epoch, t["epochs"]):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]

        train_loss, global_step = run_epoch(
            model, train_loader, device, optimizer, scaler, use_amp,
            t["clip_norm"], t["pit"], f"Epoch {epoch} train",
            global_step=global_step, warmup_steps=warmup_steps, base_lr=base_lr)
        with torch.inference_mode():
            val_loss, _ = run_epoch(model, val_loader, device, use_amp=use_amp,
                                    pit=t["pit"], desc=f"Epoch {epoch} val")

        scheduler.step(val_loss) if plateau else scheduler.step()

        elapsed = time.time() - t0
        print(f"Epoch {epoch}: train {train_loss:.4f} | val {val_loss:.4f} "
              f"(SI-SDR {-val_loss:.2f} dB) | lr {lr:.1e} | {elapsed:.0f}s")

        if val_loss < best_val_loss:
            best_val_loss, bad_epochs = val_loss, 0
            save_checkpoint(ckpt_dir / "best.pt", model, optimizer, scheduler, scaler, epoch, best_val_loss, cfg, global_step)
            print("  new best, saved best.pt")
        else:
            bad_epochs += 1

        save_checkpoint(ckpt_dir / "latest.pt", model, optimizer, scheduler, scaler, epoch, best_val_loss, cfg, global_step)
        with open(log_file, "a", newline="") as f:
            csv.writer(f).writerow([epoch, lr, train_loss, val_loss, -val_loss, round(elapsed)])

        if bad_epochs >= t["patience"]:
            print(f"Early stopping: no improvement for {t['patience']} epochs")
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="config name: configs/<model>.yaml, outputs in checkpoints/<model>/ "
                        "(e.g. incgru, sepreformer, convtasnet, convtasnet_l4)")
    p.add_argument("--data-root", default=config.DATA_ROOT)
    p.add_argument("--checkpoint-dir", default=None, help="default: checkpoints/<model>")
    p.add_argument("--resume", action="store_true", help="continue from checkpoints/<model>/latest.pt")
    p.add_argument("--from-best", action="store_true",
                   help="with --resume: load weights only from best.pt (fresh optimizer)")
    p.add_argument("--compile", action="store_true", help="torch.compile (slow to compile for Ind-CGRU)")
    p.add_argument("--num-workers", type=int, default=4)
    # overrides of configs/<model>.yaml
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--samples-per-epoch", type=int)
    p.add_argument("--val-samples", type=int)
    p.add_argument("--fixed-order", action="store_true",
                   help="disable PIT (only if source 1 always arrives before source 2)")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None, help="mixed precision on/off")
    train(p.parse_args())
