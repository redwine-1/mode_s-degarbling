# ADS-B signal separation: Ind-CGRU vs SepReformer

Separate two overlapped ("garbled") ADS-B signals received on a single antenna, and compare
separators on identical data. Two models are included:

| Model | Source |
|---|---|
| **Ind-CGRU** | Li & Bi, *Independently convolutional gated recurrent neural unit for space-based ADS-B signal separation with single antenna*, EURASIP J. Adv. Signal Process. 2023:127 |
| **SepReformer** | `SepReformer/` (third-party code, not modified) |

Both take the complex I/Q mixture and output two complex signals. They share the data, the loss
(negative complex SI-SDR with permutation-invariant training) and the trainer, so results are
comparable. Design decisions and open TODOs are in [claude.md](claude.md).

## Folder layout

```
.
├── train.py                  # shared trainer:  python train.py --model <name>
├── config.py                 # paths, sample rate, mixing ranges
├── data.py                   # mixture dataset + dataloaders
├── losses.py                 # shared loss (complex SI-SDR + PIT)
├── configs/
│   ├── incgru.yaml           # model + training settings per model
│   └── sepreformer.yaml
├── models/
│   ├── __init__.py           # build_model(name, **params)
│   ├── incgru/
│   │   ├── __init__.py       # build()
│   │   └── model.py          # Ind-CGRU network + loss (unchanged original file)
│   └── sepreformer/
│       └── __init__.py       # adapter around SepReformer/
├── SepReformer/              # third-party SepReformer code (untouched)
├── notebooks/
│   └── create_dataset.ipynb  # data download/conversion + mixture generation
├── dataset/                  # data (not code), see below
├── checkpoints/              # created by train.py: checkpoints/<model>/
├── legacy/                   # old scripts, kept for reference; safe to delete
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

Run everything from the repository root.

## Data

All data lives in `dataset/` (about 20 GB, ignored by git, tracked with DVC).

```
dataset/
├── iq/iq_array_{id}.npy      # clean sources, complex, 976 samples at 8 MHz
├── bits/bits_{id}.npy        # 112-bit message for each source
├── snr_index.csv             # SNR of each source
└── mixed/
    ├── split_ids.json        # which source ids went into which split
    └── {train,val,test}/mixed_signal_{i}.pt
```

Each `mixed_signal_{i}.pt` is a dict: `mixed_signal`, `target_1`, `target_2` (complex64, length
1176, `target_1 + target_2 == mixed_signal`), plus `signal_1_id`, `signal_2_id`, `sir`,
`offset_freq`, `relative_delay`, `delay_samples`.

To (re)build the data, run `notebooks/create_dataset.ipynb` top to bottom:

1. download the IEEE DataPort 25320 files,
2. convert the CSV and `.mat` records to `iq/` and `bits/` (the `.mat` records are resampled 10 → 8 MHz),
3. the last cell builds the mixtures. Sources are split 80/10/10 *before* mixing, so no source
   appears in two splits. The SIR, frequency offset and delay ranges come from `config.py`.

The notebook uses paths relative to the repo root. `.vscode/settings.json` sets this for VS Code;
in other Jupyter front-ends start the kernel from the repo root.

## Training

```bash
python train.py --model incgru
python train.py --model sepreformer
```

Useful flags (all optional, they override `configs/<model>.yaml`):

| Flag | Meaning |
|---|---|
| `--resume` | continue from `checkpoints/<model>/latest.pt` |
| `--resume --from-best` | load weights only from `best.pt`, fresh optimizer |
| `--epochs`, `--batch-size`, `--lr` | basic hyper-parameters |
| `--samples-per-epoch`, `--val-samples` | use smaller subsets (quick tests) |
| `--fixed-order` | disable PIT |
| `--amp` / `--no-amp` | mixed precision on/off |
| `--compile` | `torch.compile` (slow to compile for Ind-CGRU) |
| `--checkpoint-dir` | write somewhere else than `checkpoints/<model>/` |

Quick smoke test:

```bash
python train.py --model incgru --epochs 1 --samples-per-epoch 96 --val-samples 48 --checkpoint-dir /tmp/test_run
```

Each run writes to `checkpoints/<model>/`:

- `best.pt`: best validation loss, `latest.pt`: last epoch (both include the config used),
- `training_log.csv`: epoch, lr, train/val loss, val SI-SDR (dB), time,
- `config.yaml`: the resolved settings of the run.

The test split is not touched by training. Choose checkpoints on validation only.

### Per-model settings

`configs/<model>.yaml` holds the model parameters and the training recipe. They currently follow
each model's original setup, so they are **not identical**:

| | Ind-CGRU | SepReformer |
|---|---|---|
| batch size | 6 | 16 |
| optimizer | Adam, lr 1e-3 | AdamW, lr 1e-3, wd 1e-2 |
| scheduler | ReduceLROnPlateau (×0.1, patience 3) | CosineAnnealingWarmRestarts (T_0 35, T_mult 2) |
| early stopping | 10 epochs | 5 epochs |
| mixed precision | off | on |

For a strictly fair comparison, align the ones you consider part of the "same conditions"
(epoch budget, early stopping, batch size) in the two yaml files.

## Adding a new model

1. Create `models/<name>/__init__.py` with `build(**params) -> torch.nn.Module`.
   The module must map a complex mixture `(B, T)` to complex estimates `(B, num_sources, T)`.
   Put the network code next to it (e.g. `models/<name>/model.py`). For third-party code, copy
   what `models/sepreformer/__init__.py` does: a thin wrapper that converts input/output.
2. Create `configs/<name>.yaml` (copy one of the existing files). `model.params` are passed to `build`.
3. Run `python train.py --model <name>`.

The trainer, data, loss and checkpoints need no changes.

## Notes

- `models/incgru/model.py` is the original Ind-CGRU file and `SepReformer/` is third-party code.
  Neither is modified. Ask before changing them.
- `losses.py` re-exports the loss from `models/incgru/model.py`, so every model is trained with
  the same code.
- SepReformer's auxiliary per-stage outputs are ignored; both models use the same final-output
  loss. Its parameter count therefore includes the unused auxiliary decoder heads
  (`out_layer_bn`, `decoder_bn`), which matters when you report params for the comparison.
- Not implemented yet (see the TODO list in [claude.md](claude.md)): bit-label CRC cleaning,
  the PPM decoder, evaluation (decoding accuracy / BER), and MACs / inference time.
