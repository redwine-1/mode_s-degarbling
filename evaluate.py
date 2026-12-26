"""
Decoding accuracy and BER of every trained separator.

    python evaluate.py                                   # 10,000 val mixtures, all models
    python evaluate.py --split test --num-mixtures 0     # final comparison, whole test split
    python evaluate.py --models incgru sepreformer

For each mixture: separate it with checkpoints/<model>/best.pt, pair the two outputs with the two
targets (best SI-SDR, as in PIT training), decode both with ppm_decoder.py and compare the bits with
dataset/bits/. The known delay of signal 2 is given to the decoder for every model.

Which signals count: the CLEAN target is decoded first. If its bits differ from dataset/bits/, the
decoder itself cannot read that signal, so it is left out for every model. This is done separately
for the two decoder modes (with and without CRC), so all models share the same signals per mode.

Outputs in results/<split>_<number of mixtures>/:
    reference.csv    one row per signal: mixing parameters, SNR, errors on the clean target
    mixture.csv      one row per signal: errors when decoding the raw mixture (lower bound)
    <model>.csv      one row per signal: errors on the separated signal, SI-SDR
    summary.csv      accuracy and BER of every <model>.csv in the folder
"""
import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")            # one thread per decoder process
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import config
from data import make_loader
from losses import si_sdr_complex
from models import build_model
from ppm_decoder import N_BITS, decode

MODELS = ["incgru", "sepreformer", "convtasnet", "convtasnet_l4"]
MODES = {"crc": "with CRC", "nocrc": "without CRC"}


def count_errors(iq, delay, source_id):
    """Bit errors against dataset/bits/ in both decoder modes, and whether the CRC passed."""
    label = np.load(config.BITS_DIR / f"bits_{source_id}.npy")
    bits, ok = decode(iq, delay)
    bits_nocrc, _ = decode(iq, delay, use_crc=False)
    return int((bits != label).sum()), int((bits_nocrc != label).sum()), ok


def submit(pool, signals, meta):
    """Queue the decoding of a batch. signals: complex (B, 2, T), in target order."""
    signals = signals.cpu().numpy()
    delays = np.stack([np.zeros(len(signals), int), meta["delay_samples"].numpy()], 1)
    ids = np.stack([meta["signal_1_id"].numpy(), meta["signal_2_id"].numpy()], 1)
    jobs = [(signals[b, s], int(delays[b, s]), int(ids[b, s])) for b in range(len(signals)) for s in (0, 1)]
    return pool.starmap_async(count_errors, jobs)


def to_frame(jobs, names, **columns):
    rows = [r for job in jobs for r in job.get()]
    df = pd.DataFrame(rows, columns=["errors_crc", "errors_nocrc", "crc_ok"])
    df.insert(0, "mixture", np.repeat(names, 2))
    df.insert(1, "signal", np.tile([1, 2], len(names)))
    return df.assign(**columns)


def run_reference(loader, names, pool, out_dir):
    clean, mixed, meta_rows = [], [], []
    for mixture, targets, meta in tqdm(loader, desc="clean targets + mixture"):
        clean.append(submit(pool, targets, meta))
        mixed.append(submit(pool, mixture[:, None].expand(-1, 2, -1), meta))
        meta_rows.append(pd.DataFrame({k: v.numpy() for k, v in meta.items()}))
    meta = pd.concat(meta_rows)
    snr = pd.read_csv(config.DATA_ROOT / "snr_index.csv", index_col="index")["snr"]
    ids = meta[["signal_1_id", "signal_2_id"]].to_numpy().ravel()
    params = {k: np.repeat(meta[k].to_numpy(), 2) for k in ("sir", "offset_freq", "delay_samples")}
    to_frame(clean, names, source_id=ids, snr=snr.loc[ids].to_numpy(), **params).to_csv(
        out_dir / "reference.csv", index=False)
    to_frame(mixed, names).to_csv(out_dir / "mixture.csv", index=False)


@torch.inference_mode()
def run_model(name, loader, names, pool, out_dir, device):
    ckpt = torch.load(config.CHECKPOINT_DIR / name / "best.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["model"]["name"], **cfg["model"]["params"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    use_amp = cfg["train"]["amp"] and device.type == "cuda"       # same as in validation

    jobs, si_sdr = [], []
    for mixture, targets, meta in tqdm(loader, desc=f"{name} (epoch {ckpt['epoch']})"):
        targets = targets.to(device)
        with torch.autocast(device.type, enabled=use_amp):
            est = model(mixture.to(device))
        same = si_sdr_complex(est, targets)                       # (B, 2)
        swapped = si_sdr_complex(est.flip(1), targets)
        swap = swapped.sum(1) > same.sum(1)
        est = torch.where(swap[:, None, None], est.flip(1), est)
        si_sdr.append(torch.where(swap[:, None], swapped, same).cpu().numpy().ravel())
        jobs.append(submit(pool, est, meta))
    to_frame(jobs, names, si_sdr=np.concatenate(si_sdr)).to_csv(out_dir / f"{name}.csv", index=False)


def summarize(out_dir):
    reference = pd.read_csv(out_dir / "reference.csv")
    rows = []
    for name in ["mixture"] + sorted(p.stem for p in out_dir.glob("*.csv")
                                     if p.stem not in ("reference", "mixture", "summary")):
        df = pd.read_csv(out_dir / f"{name}.csv")
        assert (df[["mixture", "signal"]] == reference[["mixture", "signal"]]).all(axis=None), name
        for mode, mode_name in MODES.items():
            counted = reference[f"errors_{mode}"] == 0            # the decoder reads the clean target
            errors = df.loc[counted, f"errors_{mode}"]
            signal = df.loc[counted, "signal"]
            rows.append({
                "mode": mode_name, "model": name,
                "signals": int(counted.sum()), "left_out": int((~counted).sum()),
                "accuracy_%": 100 * (errors == 0).mean(),
                "accuracy_signal_1_%": 100 * (errors[signal == 1] == 0).mean(),
                "accuracy_signal_2_%": 100 * (errors[signal == 2] == 0).mean(),
                "BER": errors.sum() / (len(errors) * N_BITS),
                "si_sdr_db": df["si_sdr"].mean() if "si_sdr" in df else np.nan})
    summary = pd.DataFrame(rows).sort_values(["mode", "accuracy_%"], ascending=[True, False])
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=MODELS, help="folders in checkpoints/")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--num-mixtures", type=int, default=10000, help="first N mixtures, 0 = whole split")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=12, help="decoder processes")
    args = p.parse_args()

    with Pool(args.workers) as pool:                              # forked before CUDA starts
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        loader = make_loader(args.split, args.batch_size, num_samples=args.num_mixtures or None,
                             return_meta=True)
        names = [f.removesuffix(".pt") for f in loader.dataset.files]
        names = names[:args.num_mixtures or None]
        out_dir = config.ROOT / "results" / f"{args.split}_{len(names)}"
        out_dir.mkdir(parents=True, exist_ok=True)

        run_reference(loader, names, pool, out_dir)
        for name in args.models:
            run_model(name, loader, names, pool, out_dir, device)
    summarize(out_dir)
