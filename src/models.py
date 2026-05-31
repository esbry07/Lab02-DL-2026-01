"""Modelos del laboratorio."""

import torch
import torch.nn as nn


class ShallowMultiLabelNet(nn.Module):
    """
    Red neuronal poco profunda.
    input -> hidden (ReLU + Dropout) -> output
    """

    def __init__(
        self,
        input_dim: int = 15,
        hidden_dim: int = 32,
        dropout: float = 0.3,
        output_dim: int = 3,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = self.relu(self.fc1(inputs))
        hidden = self.dropout(hidden)
        return self.fc2(hidden)


class DeeperMultiLabelNet(nn.Module):
    """
    Red mas profunda con dos capas ocultas.
    Se puede usar para comparar contra ShallowMultiLabelNet
    durante la busqueda de hiperparametros.
    """

    def __init__(
        self,
        input_dim: int = 15,
        hidden_dim: int = 64,
        dropout: float = 0.3,
        output_dim: int = 3,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)
