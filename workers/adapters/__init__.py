"""Built-in reference adapters for PigMark v1.0 (20-line drop-in model contract)."""

from .base import EEGAdapter
from .cbramod import CBraModAdapter
from .csbrain import CSBrainAdapter
from .dummy import DummyEEGAdapter
from .peeg import PEEGAdapter
from .reve import REVEAdapter

__all__ = [
    "EEGAdapter",
    "PEEGAdapter",
    "REVEAdapter",
    "CBraModAdapter",
    "CSBrainAdapter",
    "DummyEEGAdapter",
]
