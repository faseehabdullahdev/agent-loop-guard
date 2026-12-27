"""LoopGuard package."""

__version__ = "0.1.0"

from loopguard.breaker import CircuitOpenError, LoopGuard
from loopguard.config import LoopGuardConfig
from loopguard.detector import LoopDetector, canonical_call_hash
from loopguard.models import BreakerDecision, BreakerState, TripReason

__all__ = [
    "BreakerDecision",
    "BreakerState",
    "CircuitOpenError",
    "LoopDetector",
    "LoopGuard",
    "LoopGuardConfig",
    "TripReason",
    "__version__",
    "canonical_call_hash",
]
