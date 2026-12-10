"""clausewitz-rl: Continual Reinforcement Learning in a 12x12 Fog-of-War Hex Wargame."""

from clausewitz.doctrine import DOCTRINE_DIM, THEATER_ORDER, THEATERS, DoctrineConfig, Terrain, UnitType
from clausewitz.game import HOLD, N_ACTIONS, WargameEnv
from clausewitz.obs import CanonicalObs, GLOBAL_DIM, OBS_CHANNELS, encode_observation

__all__ = [
    "CanonicalObs",
    "DOCTRINE_DIM",
    "DoctrineConfig",
    "GLOBAL_DIM",
    "HOLD",
    "N_ACTIONS",
    "OBS_CHANNELS",
    "THEATERS",
    "THEATER_ORDER",
    "Terrain",
    "UnitType",
    "WargameEnv",
    "encode_observation",
]
