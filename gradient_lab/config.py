"""Application-wide constants, defaults, and configuration values."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ThemePalette:
    """Neutral carbon/zinc software UI color palette."""

    background: str = "#09090B"
    surface: str = "#111114"
    surface_elevated: str = "#18181B"
    border: str = "#27272A"
    border_subtle: str = "#1E1E22"
    text_primary: str = "#FAFAFA"
    text_secondary: str = "#A1A1AA"
    text_muted: str = "#71717A"
    accent_primary: str = "#3B82F6"  # Engineering cobalt blue
    accent_secondary: str = "#06B6D4"  # Crisp cyan-teal
    accent_success: str = "#10B981"  # Emerald
    accent_warning: str = "#F59E0B"  # Amber
    accent_danger: str = "#EF4444"  # Crimson red


PALETTE = ThemePalette()

DEFAULT_RANDOM_SEED: int = 42
DEFAULT_TEST_SIZE: float = 0.2
DEFAULT_LEARNING_RATE: float = 0.05
DEFAULT_MAX_ITERATIONS: int = 100
DEFAULT_TOLERANCE: float = 1e-8
MAX_DIVERGENCE_THRESHOLD: float = 1e12
MIN_POLY_DEGREE: int = 1
MAX_POLY_DEGREE: int = 10
