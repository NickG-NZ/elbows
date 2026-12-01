"""How to learn each task: one module per task (or family), registered by name in `registry.py`."""

from .base import Recipe
from .registry import RECIPES

__all__ = ["RECIPES", "Recipe"]
