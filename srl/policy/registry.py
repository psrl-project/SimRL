"""Maps a preset name to its policy class."""

from __future__ import annotations

from .areal import ArealPolicy
from .dressage import DressagePolicy
from .nemo_rl import NeMoRLPolicy
from .openrlhf import OpenRLHFPolicy
from .prime_rl import PrimeRLPolicy
from .psrl import PSRLPolicy
from .roll import RollPolicy
from .skyrl import SkyRLPolicy
from .slime import SlimePolicy
from .stacked import StackedPolicy
from .trl import TRLPolicy
from .verl import VerlPolicy
from .verl_v1 import VerlV1Policy

POLICY_REGISTRY: dict[str, type] = {
    "psrl": PSRLPolicy,
    "areal": ArealPolicy,
    "roll": RollPolicy,
    "slime": SlimePolicy,
    "verl": VerlPolicy,
    "verl_v1": VerlV1Policy,
    "skyrl": SkyRLPolicy,
    "openrlhf": OpenRLHFPolicy,
    "dressage": DressagePolicy,
    "nemo_rl": NeMoRLPolicy,
    "trl": TRLPolicy,
    "prime_rl": PrimeRLPolicy,
    "stacked": StackedPolicy,
}
