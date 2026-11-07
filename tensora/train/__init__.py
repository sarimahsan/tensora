"""tensora training package: trainer, optimizer, loss, and checkpointing."""

from tensora.runtime import apply_jax_compat_shims

apply_jax_compat_shims()

from tensora.train.checkpoint import load_checkpoint, save_checkpoint
from tensora.train.loss import compute_chunked_cross_entropy, compute_masked_cross_entropy
from tensora.train.trainer import Trainer, TrainingConfig, compute_loss, create_optimizer

__all__ = [
    "Trainer",
    "TrainingConfig",
    "compute_chunked_cross_entropy",
    "compute_loss",
    "compute_masked_cross_entropy",
    "create_optimizer",
    "load_checkpoint",
    "save_checkpoint",
]
