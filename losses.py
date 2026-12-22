"""
Loss shared by every model: negative complex SI-SDR with permutation-invariant training.

This is deliberately one implementation for all models (fair comparison, see claude.md).
It is the one that ships with the Ind-CGRU file, re-exported here so other code never
has to import from a specific model.
"""
from models.incgru.model import neg_si_sdr_loss, si_sdr_complex

__all__ = ["neg_si_sdr_loss", "si_sdr_complex"]
