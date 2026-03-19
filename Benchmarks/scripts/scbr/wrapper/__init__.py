"""
SCBR Wrapper Module - Reexportación de clases principales.

Permite hacer:
    from scbr.wrapper import SCBR_CaseBaseWrapper, SCBR_KNNResultWrapper, SCBR_NativeLoader
"""
from .SCBR_CaseBaseWrapper import SCBR_CaseBaseWrapper
from .SCBR_KNNResultWrapper import SCBR_KNNResultWrapper
from .SCBR_NativeLoader import SCBR_NativeLoader

__all__ = [
    "SCBR_CaseBaseWrapper",
    "SCBR_KNNResultWrapper",
    "SCBR_NativeLoader",
]
