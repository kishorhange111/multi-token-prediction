"""Multi-token prediction from scratch."""

from .decode import blockwise, greedy
from .model import Config, MTPModel, mtp_backward

__all__ = ["Config", "MTPModel", "blockwise", "greedy", "mtp_backward"]
