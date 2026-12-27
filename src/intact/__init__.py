"""INTACT v26.5: Neuro-Symbolic Counterfactual World Modeling and Split-Conformal Runtime Shielding."""

from intact.atomic_ast_v26_0 import AtomicBashDecomposer, AtomicBashEffect
from intact.hybrid_backbone_v26_0 import HybridBackboneV26, extract_bash_cmd
from intact.real_bash_env import EpisodeSpec, RealBashEnv
from intact.slot_wm_v26_0 import (
    DirectORMH1,
    RandomizedPriorQuantileHead,
    SafeRMSNorm,
    SparseCausalSlotWM,
    SplitConformalAtomicShield,
    compute_scs_wm_loss,
    count_trainable_params,
)

__version__ = "26.5.0"

__all__ = [
    "__version__",
    "AtomicBashDecomposer",
    "AtomicBashEffect",
    "DirectORMH1",
    "EpisodeSpec",
    "HybridBackboneV26",
    "RandomizedPriorQuantileHead",
    "RealBashEnv",
    "SafeRMSNorm",
    "SparseCausalSlotWM",
    "SplitConformalAtomicShield",
    "compute_scs_wm_loss",
    "count_trainable_params",
    "extract_bash_cmd",
]
