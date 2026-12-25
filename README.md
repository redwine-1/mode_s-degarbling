# ADS-B signal separation: Ind-CGRU vs SepReformer vs Conv-TasNet

Separate two overlapped ("garbled") ADS-B signals received on a single antenna, and compare
separators on identical data. Three models are included:

| Model | Source |
|---|---|
| **Ind-CGRU** | Li & Bi, *Independently convolutional gated recurrent neural unit for space-based ADS-B signal separation with single antenna*, EURASIP J. Adv. Signal Process. 2023:127 |
| **SepReformer** | `SepReformer/` (third-party code, not modified) |
| **Conv-TasNet** | Luo & Mesgarani, *Conv-TasNet: Surpassing Ideal Time-Frequency Magnitude Masking for Speech Separation*, IEEE/ACM TASLP 2019; `ConvTasNet/` is the official [naplab repo](https://github.com/naplab/Conv-TasNet) (not modified). Trained twice: paper default L = 16 and L = 4. |

All take the complex I/Q mixture and output two complex signals. They share the data, the loss
(negative complex SI-SDR with permutation-invariant training) and the trainer, so results are
comparable. Design decisions and open TODOs are in [CLAUDE.md](CLAUDE.md). Both papers are in
`papers/`.

## Folder layout

```
.
├── train.py                  # shared trainer:  python train.py --model <name>
├── config.py                 # paths, sample rate, mixing ranges
├── data.py                   # mixture dataset + dataloaders
├── losses.py                 # shared loss (complex SI-SDR + PIT)
├── configs/
│   ├── incgru.yaml           # model + training settings per run
│   ├── sepreformer.yaml
│   ├── convtasnet.yaml       # Conv-TasNet, paper defaults (L = 16)
│   └── convtasnet_l4.yaml    # Conv-TasNet ablation, L = 4 (same frames as Ind-CGRU)
├── models/
│   ├── __init__.py           # build_model(name, **params)
│   ├── incgru/
│   │   ├── __init__.py       # build()
│   │   └── model.py          # Ind-CGRU network + loss (unchanged original file)
│   ├── sepreformer/
│   │   └── __init__.py       # adapter around SepReformer/
│   └── convtasnet/
│       └── __init__.py       # adapter around ConvTasNet/ (uses its TCN, 2-channel enc/dec)
├── SepReformer/              # third-party SepReformer code (untouched)
├── ConvTasNet/               # official naplab Conv-TasNet code (untouched, CC BY-NC-SA 3.0)
├── papers/                   # Ind-CGRU and Conv-TasNet papers (PDF)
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

`ConvTasNet/` is a copy of the official repo. If it is missing, get it with:

```bash
git clone https://github.com/naplab/Conv-TasNet.git ConvTasNet && rm -rf ConvTasNet/.git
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
python train.py --model convtasnet       # Conv-TasNet, L = 16 (paper default)
python train.py --model convtasnet_l4    # Conv-TasNet, L = 4 (ablation)
```

`--model` is the name of a file in `configs/`. Its `model.name` picks the code in `models/`, so
`convtasnet` and `convtasnet_l4` use the same model code with different settings and write to
separate folders (`checkpoints/convtasnet/`, `checkpoints/convtasnet_l4/`).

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

`configs/<model>.yaml` holds the model parameters and the training recipe. The epoch budget,
batch size, early stopping, data, loss and PIT are the same for all models; the optimizer and
scheduler follow each model's own paper/recipe:

| | Ind-CGRU | SepReformer | Conv-TasNet (both L) |
|---|---|---|---|
| epochs / samples per epoch | 100 / 60,000 | 100 / 60,000 | 100 / 60,000 |
| batch size | 64 (paper: 6) | 64 | 64 (paper: not stated) |
| optimizer | Adam, lr 1e-3 | AdamW, lr 1e-3, wd 1e-2 | Adam, lr 1e-3 |
| warmup | none | 1000 steps, linear | none |
| scheduler (on val loss) | plateau ×0.1, patience 3 | plateau ×0.8, patience 3 | plateau ×0.5, patience 3 |
| early stopping | 10 epochs | 10 epochs | 10 epochs |
| grad clipping | 5 | 5 | 5 |
| mixed precision | off | on | off |

### Conv-TasNet: L = 16 and L = 4

The architecture follows the paper's best non-causal model (Table II, "Conv-TasNet-gLN"):
N = 512 encoder filters, B = Sc = 128, H = 512, P = 3, X = 8 blocks × R = 3 repeats, gLN, linear
encoder/decoder without bias, sigmoid masks, stride L/2. About 5.07M parameters.

L is the encoder filter length in samples; it is the same thing as K in the Ind-CGRU paper.

| Run | L | Stride | At 8 MHz | Frames for T = 1176 |
|---|---|---|---|---|
| `convtasnet` | 16 (paper default) | 8 | 2 µs window = 2 ADS-B bits, hop = 1 bit | 150 |
| `convtasnet_l4` | 4 | 2 | 0.5 µs window = 1 PPM pulse (same as Ind-CGRU K = 4) | 590 |

The paper picked L = 16 for 8 kHz speech. The L = 4 run gives Conv-TasNet the same encoder
frames as Ind-CGRU, so the difference between the two comes from the separator only.
L = 4 has ~4× more frames: about 11 GiB of activations at batch 64 (vs ~3 GiB for L = 16), so it
is slower and needs most of a 16 GB GPU. If it runs out of memory, use `--batch-size 32` and
report it.

Differences from the original `TasNet` class: the encoder takes 2 channels (I, Q) and the
decoder returns 2 channels, the same change as for Ind-CGRU. The TCN separator is the original
code, imported unchanged from `ConvTasNet/utility/models.py`.

## Adding a new model

1. Create `models/<name>/__init__.py` with `build(**params) -> torch.nn.Module`.
   The module must map a complex mixture `(B, T)` to complex estimates `(B, num_sources, T)`.
   Put the network code next to it (e.g. `models/<name>/model.py`). For third-party code, copy
   what `models/sepreformer/__init__.py` does: a thin wrapper that converts input/output.
2. Create `configs/<name>.yaml` (copy one of the existing files). `model.params` are passed to `build`.
3. Run `python train.py --model <name>`.

The trainer, data, loss and checkpoints need no changes.

## Notes

- `models/incgru/model.py` is the original Ind-CGRU file; `SepReformer/` and `ConvTasNet/` are
  third-party code. None of them is modified. Ask before changing them.
- In the original Conv-TasNet TCN the last block's residual conv (`separator.TCN.23.res_out`,
  65,664 params) is computed but never used, because the output is the sum of the skip paths.
  Subtract it when you report parameters (5,066,929 total, 5,001,265 used for L = 16).
- `ConvTasNet/` is licensed CC BY-NC-SA 3.0 (non-commercial). Cite the paper.
- `losses.py` re-exports the loss from `models/incgru/model.py`, so every model is trained with
  the same code.
- SepReformer's auxiliary per-stage outputs are ignored; both models use the same final-output
  loss. Its parameter count therefore includes the unused auxiliary decoder heads
  (`out_layer_bn`, `decoder_bn`), which matters when you report params for the comparison.
- Not implemented yet (see the TODO list in [CLAUDE.md](CLAUDE.md)): bit-label CRC cleaning,
  the PPM decoder, evaluation (decoding accuracy / BER), and MACs / inference time.
