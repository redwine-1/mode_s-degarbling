"""
Classical (non-learned) ADS-B PPM decoder: complex IQ at 8 MHz -> 112 bits.

    from ppm_decoder import decode
    bits, crc_ok = decode(np.load("dataset/iq/iq_array_0.npy"))

    python ppm_decoder.py 0            # decode one record and compare with its stored bits

Timing (8 samples per bit). A gr-adsb record starts at the CENTRE of the first preamble pulse, so
bit k is 1 if the pulse at sample 64 + 8k (first half) is stronger than at 64 + 8k + 4 (second half).

Records from the .mat file (ids >= 30367) do not keep that timing. The authors' csv2mat converter
dropped every sample with I == 0 and Q > 0 (about 1 per record), so everything after a dropped
sample is one 10 MHz sample (0.8 samples here) early.
A Viterbi search therefore follows the timing along the message and allows such slips at a cost.

Only |x| is used, so a constant phase or gain on the input does not matter.
"""
import sys

import numpy as np
from scipy.signal import resample_poly

N_BITS = 112
SPS = 8                                  # samples per bit at 8 MHz
DATA_START = 64                          # centre of the first half of bit 0
UP = 10                                  # upsampling: timing below is in 0.1 samples
SHIFTS = np.arange(-64, 21, 2)           # timing shifts followed along the message (-6.4 .. +2.0)
# Allowed shifts for bit 0. Keep this well under one bit: the CRC is cyclic, so a message read
# one bit late can still pass it.
FIRST_SHIFT = (-30, 20)
SLIP = 4                                 # one lost 10 MHz sample = 0.8 samples = 4 steps in SHIFTS
SLIP_COSTS = (1, 2, 4)                   # cost of a slip, in units of a typical bit score
HALF_WINDOWS = (10, 5, 0)                # average +-1, +-0.5, 0 samples around each pulse centre
N_PATHS = 12                             # best timing paths checked with the CRC
PAD = 10                                 # samples added on both sides, covers the shifts
CRC_POLY = 0x1FFF409                     # Mode S 24-bit CRC generator


def _crc_table():
    """Remainder of each single bit position; the CRC of a message is the XOR over its 1 bits."""
    table, r = [], 1
    for _ in range(N_BITS):
        table.append(r)
        r <<= 1
        if r >> 24:
            r ^= CRC_POLY
    return np.array(table[::-1])


CRC_TABLE = _crc_table()


def crc_ok(bits):
    """True where (..., 112) bits pass the Mode S CRC (DF17/DF18). All zeros is rejected."""
    bits = np.asarray(bits).astype(bool)
    remainder = np.bitwise_xor.reduce(np.where(bits, CRC_TABLE, 0), axis=-1)
    return (remainder == 0) & bits.any(-1)


def _level_score(a, b):
    """
    Bit score that compares both halves with the typical pulse and gap levels of the record.
    Errors are clipped, so a burst from another aircraft counts less than with a plain a - b.
    """
    high = np.median(np.maximum(a, b), axis=1, keepdims=True)
    low = np.median(np.minimum(a, b), axis=1, keepdims=True)

    def error(x, level):
        return np.minimum(np.abs(x - level), high - low)

    return error(a, low) + error(b, high) - error(a, high) - error(b, low)


def _best_paths(score, slip_cost):
    """Viterbi over timing. score: (shifts, bits). Returns bit scores (N_PATHS, bits), best first."""
    q = np.abs(score)
    n = len(SHIFTS)
    cost = slip_cost * np.median(q.max(0))
    total = np.where((SHIFTS >= FIRST_SHIFT[0]) & (SHIFTS <= FIRST_SHIFT[1]), q[:, 0], -np.inf)
    previous = np.zeros((N_BITS, n), dtype=int)
    for k in range(1, N_BITS):
        slipped = np.full(n, -np.inf)
        slipped[:-SLIP] = total[SLIP:] - cost
        use = slipped > total
        previous[k] = np.arange(n) + SLIP * use
        total = np.where(use, slipped, total) + q[:, k]

    state = np.argsort(-total)[:N_PATHS]
    path = np.empty((len(state), N_BITS), dtype=int)
    for k in range(N_BITS - 1, -1, -1):
        path[:, k] = state
        state = previous[k][state]
    return score[path, np.arange(N_BITS)]


def decode(iq, delay=0, use_crc=True):
    """
    iq: complex (T,) at 8 MHz. delay: samples before the record starts (mixtures: `delay_samples`
    for target/estimate 2, 0 for signal 1).
    Returns (bits uint8 (112,), crc_ok bool).

    use_crc=True: several timing paths and windows are tried until one passes the CRC; if none does,
    the most likely one is returned. use_crc=False: always the most likely one.
    """
    iq = np.asarray(iq)[delay:delay + DATA_START + SPS * (N_BITS + 1)]
    after = DATA_START + SPS * (N_BITS + 1) - len(iq) + PAD
    mag = np.abs(resample_poly(np.pad(iq, (PAD, after)), UP, 1))
    centres = (PAD + DATA_START + SPS * np.arange(N_BITS)) * UP

    halves = []
    for h in HALF_WINDOWS:
        idx = SHIFTS[:, None, None] + centres[None, :, None] + np.arange(-h, h + 1)
        halves.append((mag[idx].mean(-1), mag[idx + SPS // 2 * UP].mean(-1)))

    best = None
    for score_fn in (_level_score, np.subtract):
        for a, b in halves:
            score = score_fn(a, b)
            for slip_cost in SLIP_COSTS:
                candidates = (_best_paths(score, slip_cost) > 0).astype(np.uint8)
                if best is None:
                    best = candidates[0]
                    if not use_crc:
                        return best, bool(crc_ok(best))
                passed = np.nonzero(crc_ok(candidates))[0]
                if len(passed):
                    return candidates[passed[0]], True
    return best, False


if __name__ == "__main__":
    i = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    bits, ok = decode(np.load(f"dataset/iq/iq_array_{i}.npy"))
    label = np.load(f"dataset/bits/bits_{i}.npy")
    print("message   :", f"{int(''.join(map(str, bits)), 2):028X}")
    print("CRC ok    :", ok)
    print("bit errors:", int((bits != label).sum()), "of", N_BITS)
