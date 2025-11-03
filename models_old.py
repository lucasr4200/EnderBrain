import torch
import torch.nn as nn
import torch.nn.functional as F

# models.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class NatureCNN(nn.Module):
    """Flexible DQN visual encoder that adapts to any frame size."""
    def __init__(self, in_shape):
        super().__init__()
        c, h, w = in_shape  # (C,H,W)
        # Standard DQN conv stack
        self.conv1 = nn.Conv2d(c, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

        # Infer flatten size automatically
        with torch.no_grad():
            dummy = torch.zeros(1, c, h, w)
            z = self._conv(dummy)
            self.flatten_dim = z.view(1, -1).shape[1]

        self.fc1 = nn.Linear(self.flatten_dim, 512)

    def _conv(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        return x

    def forward(self, x):
        x = self._conv(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return x


class DQNHead(nn.Module):
    """Final Q-value layer attached to NatureCNN body."""
    def __init__(self, in_shape, n_actions):
        super().__init__()
        self.body = NatureCNN(in_shape)
        self.q = nn.Linear(512, n_actions)

    def forward(self, x):
        x = self.body(x)
        return self.q(x)
