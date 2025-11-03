from typing import Dict, Any, List
import numpy as np

# Define compact, learnable discrete action sets.
# In MineRL, actions include: forward/back, jump, attack, camera (pitch/yaw), etc.
# Here we define a small nav set: forward, turn left/right, forward+jump, noop, etc.

SMALL_NAV = [
    {"forward": 0, "jump": 0, "attack": 0, "turn": 0},   # noop
    {"forward": 1, "jump": 0, "attack": 0, "turn": 0},
    {"forward": 1, "jump": 1, "attack": 0, "turn": 0},
    {"forward": 0, "jump": 0, "attack": 0, "turn": -1},  # turn left
    {"forward": 0, "jump": 0, "attack": 0, "turn": 1},   # turn right
]

TREECHOP = [
    {"forward": 0, "jump": 0, "attack": 0, "turn": 0},
    {"forward": 1, "jump": 0, "attack": 0, "turn": 0},
    {"forward": 1, "jump": 0, "attack": 1, "turn": 0},
    {"forward": 0, "jump": 1, "attack": 0, "turn": 0},
    {"forward": 0, "jump": 0, "attack": 1, "turn": 0},
    {"forward": 0, "jump": 0, "attack": 0, "turn": -1},
    {"forward": 0, "jump": 0, "attack": 0, "turn": 1},
]


def get_action_set(name: str) -> List[Dict[str, Any]]:
    if name == "small_nav":
        return SMALL_NAV
    if name == "treechop":
        return TREECHOP
    raise ValueError(f"Unknown action set: {name}")