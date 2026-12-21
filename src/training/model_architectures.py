"""Neural-network architectures used by AgentWeather model training."""

from __future__ import annotations

import torch
from torch import nn


class LSTMForecastNet(nn.Module):
    """LSTM regressor for a fixed 24-hour-ahead target.

    Input shape: (batch, lookback_hours, feature_count)
    Output shape: (batch, output_size)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        output_size: int = 1,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, output_size),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        sequence_output, _ = self.lstm(values)
        return self.head(sequence_output[:, -1, :])
