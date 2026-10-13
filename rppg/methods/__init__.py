"""rPPG pulse-extraction algorithms.

Every method has the signature `method(rgb, fps, **kwargs) -> np.ndarray`, taking
a (T, 3) array of per-frame spatial RGB means and returning a 1-D pulse signal of
length T. The uniform signature is what lets the benchmark sweep over methods and
preprocessing settings without special-casing any of them.

All implementations are written from scratch from the original papers. The
project cross-checks them against reference implementations, but does not depend
on one at runtime.
"""

from .green import green
from .ica import ica_poh
from .chrom import chrom
from .pos import pos
from .lgi import lgi
from .pbv import pbv
from .evm import evm

METHODS = {
    "GREEN": green,
    "ICA": ica_poh,
    "CHROM": chrom,
    "POS": pos,
    "LGI": lgi,
    "PBV": pbv,
    "EVM": evm,
}

__all__ = ["green", "ica_poh", "chrom", "pos", "lgi", "pbv", "evm", "METHODS"]

