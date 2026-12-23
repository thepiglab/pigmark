"""Built-in reference adapters for PigMark v1.0 (20-line drop-in model contract)."""

from .base import EEGAdapter
from .cbramod import CBraModAdapter
from .csbrain import CSBrainAdapter
from .dummy import DummyEEGAdapter
from .mind_eeg import MindEEGAdapter
from .neuralace import NeuralaceAdapter
from .opview import OpViewAdapter
from .peeg import PEEGAdapter
from .reve import REVEAdapter
from .ubm import UniversalBrainAdapter

__all__ = [
    "EEGAdapter",
    "PEEGAdapter",
    "REVEAdapter",
    "UniversalBrainAdapter",
    "MindEEGAdapter",
    "NeuralaceAdapter",
    "OpViewAdapter",
    "CBraModAdapter",
    "CSBrainAdapter",
    "DummyEEGAdapter",
]
