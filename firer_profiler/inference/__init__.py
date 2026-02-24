"""Neural-network inference sub-package."""

from .models import SUPPORTED_MODELS, load_model
from .classifier import classify_suspects

__all__ = ["SUPPORTED_MODELS", "load_model", "classify_suspects"]
