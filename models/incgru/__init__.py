"""Ind-CGRU (Li & Bi, 2023). The network itself is in model.py (kept unchanged)."""
from .model import IndCGRUSeparationNetwork


def build(**params):
    """params: num_sources, K, C, N, C_prime, num_blocks, rnn_kernel_size (see model.py)."""
    return IndCGRUSeparationNetwork(**params)
