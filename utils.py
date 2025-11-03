import os
import random
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class TBLogger:
    log_dir: str
    writer: Optional[SummaryWriter] = None

    def __post_init__(self):
        os.makedirs(self.log_dir, exist_ok=True)
        self.writer = SummaryWriter(self.log_dir)

    def log_scalar(self, tag: str, value: float, step: int):
        assert self.writer is not None
        self.writer.add_scalar(tag, value, step)

    def close(self):
        if self.writer:
            self.writer.flush()
            self.writer.close()