"""Model lookup table: name passed via --model -> model class."""
from .AniDet.AniDet import AniDet

MODELS = {
    "AniDet": AniDet,
}
__all__ = ["AniDet", "MODELS"]
