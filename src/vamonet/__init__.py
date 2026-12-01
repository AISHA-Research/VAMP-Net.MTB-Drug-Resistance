"""
VampNet
=======

A dual-path model for genomic drug-resistance prediction that combines
a Set-Transformer encoder (over SNP/variant tokens) with a CNN encoder
(over per-variant numerical features), joined through a gated fusion
mechanism.
"""

from .utils import seed_everything, get_device

__all__ = ["seed_everything", "get_device"]
