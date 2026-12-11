"""Multi-window granular-ball brain graph classification."""

from .mwgbgt import MWGBGT
from .model import make_config

__all__ = ["MWGBGT", "make_config"]
