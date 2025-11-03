import torch.nn as nn
from .nature_cnn import NatureCNN

class DQNHead(nn.Module):
    """Dueling DQN head composed of shared conv body + value/advantage streams."""
    def __init__(self, in_shape, n_actions):
        super().__init__()
        self.body = NatureCNN(in_shape)
        self.value = nn.Linear(512, 1)
        self.advantage = nn.Linear(512, n_actions)

    def forward(self, x):
        x = self.body(x)
        v = self.value(x)
        a = self.advantage(x)
        a_centered = a - a.mean(dim=1, keepdim=True)
        return v + a_centered
