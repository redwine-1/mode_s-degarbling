"""
Project-wide constants: paths, signal format and the mixing ranges.

Model / training hyper-parameters do NOT live here, they are in configs/<model>.yaml.
The notebook (notebooks/create_dataset.ipynb) reads the three *_RANGE values below.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ------------------------------------------------------------------ paths
DATA_ROOT = ROOT / "dataset"
IQ_DIR = DATA_ROOT / "iq"          # clean sources: iq_array_{id}.npy
BITS_DIR = DATA_ROOT / "bits"      # message bits:  bits_{id}.npy
MIXED_DIR = DATA_ROOT / "mixed"    # {train,val,test}/mixed_signal_{i}.pt
CHECKPOINT_DIR = ROOT / "checkpoints"   # checkpoints/<model>/{best,latest}.pt

# ------------------------------------------------------------------ signal
SAMPLE_RATE = 8e6                  # 8 MHz everywhere
SIGNAL_LEN = 976                   # every clean source is padded/cropped to this

# ------------------------------------------------------------------ mixing
SIR_RANGE = (0, 4)                 # dB, signal 2 relative to signal 1
OFFSET_FREQ_RANGE = (0, 2e3)       # Hz, carrier offset applied to signal 2
RELATIVE_DELAY_RANGE = (0, 25e-6)  # s, delay of signal 2
