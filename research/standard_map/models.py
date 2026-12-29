"""Next-state predictors. Public forecasters accept and return angles in radians."""

import math

import torch
from torch import Tensor, nn

from .sequence import CellStack, CfCCell, LTCCell, MinGRUCell, RBFKANLayer, SelectiveBlock

CONTROLS = ("persistence", "drift")
CELLS = {"ltc": LTCCell, "cfc": CfCCell, "mingru": MinGRUCell}
MODEL_NAMES = (*CONTROLS, "linear", "mlp", "gru", "lstm", *CELLS, "ssm", "kan", "transformer")
FEATURES = 4  # sin(I), sin(theta), cos(I), cos(theta)


def encode(state: Tensor) -> Tensor:
    return torch.cat((state.sin(), state.cos()), dim=-1)


def decode(features: Tensor) -> Tensor:
    sine, cosine = features.chunk(2, dim=-1)
    return torch.atan2(sine, cosine).remainder(math.tau)


class FixedPredictor(nn.Module):
    """Hold the observed state or apply the free-rotor (K=0) approximation."""

    def __init__(self, drift: bool, observation: str):
        super().__init__()
        self.drift = drift
        self.observation = observation

    def forward(self, history: Tensor) -> Tensor:
        action, angle = history[:, -1].unbind(dim=-1)
        if self.observation != "full":
            # I_t = theta_t - theta_{t-1}. With only one observation use zero.
            action = (
                (angle - history[:, -2, 1]).remainder(math.tau)
                if self.observation == "angle" and history.size(1) > 1
                else torch.zeros_like(angle)
            )
        if self.drift:
            angle = (angle + action).remainder(math.tau)
        return torch.stack((action, angle), dim=-1)


class HideAction(nn.Module):
    """Remove both action features from histories, never from supervision targets."""

    def __init__(self, window: int, last_only: bool):
        super().__init__()
        mask = torch.zeros(window, FEATURES)
        mask[-1 if last_only else 0 :, 1::2] = 1
        self.register_buffer("mask", mask)

    def forward(self, history: Tensor) -> Tensor:
        return history * self.mask


class LastStep(nn.Module):
    def forward(self, sequence: Tensor) -> Tensor:
        return sequence[:, -1]


class CircularModel(nn.Module):
    """Train the backbone on four Cartesian features, roll out in (I, theta) space."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, history: Tensor) -> Tensor:
        return decode(self.backbone(encode(history)))


class RecurrentModel(nn.Module):
    def __init__(self, cell, hidden: int, layers: int, dropout: float, features: int = FEATURES):
        super().__init__()
        self.rnn = cell(
            features, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, features))

    def forward(self, history: Tensor) -> Tensor:
        # On the tested XPU, inference for single-channel LSTMs at
        # width 39 gave different answers for the same window in batches of
        # 128 and 1024. A 512-item batch agrees with CPU. Pad independent
        # examples only, never time steps, and discard the padding before
        # the readout. Keep the training path and parameter layout unchanged.
        count = history.size(0)
        if (
            not self.training
            and history.device.type == "xpu"
            and isinstance(self.rnn, nn.LSTM)
            and self.rnn.input_size == 1
            and count < 512
        ):
            history = nn.functional.pad(history, (0, 0, 0, 0, 0, 512 - count))
        sequence, _ = self.rnn(history)
        return self.head(sequence[:count, -1])


class TransformerModel(nn.Module):
    """Encoder forecasting the next vector, with sinusoidal time positions."""

    def __init__(self, input_dim, d_model, nhead, num_encoder_layers, dim_feedforward, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Linear(input_dim, d_model)
        frequencies = 10000.0 ** (-torch.arange(0, d_model, 2) / d_model)
        self.register_buffer("frequencies", frequencies, persistent=False)
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, activation="gelu", batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            layer, num_encoder_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )
        # TransformerEncoder clones a single layer. Start each copy with independent weights.
        for parameter in self.transformer_encoder.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)
        self.fc1 = nn.Linear(d_model, d_model * 2)
        self.fc2 = nn.Linear(d_model * 2, input_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, src: Tensor) -> Tensor:
        times = torch.arange(src.size(1), device=src.device)[:, None]
        phase = times * self.frequencies
        position = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
        embedded = self.embedding(src) * math.sqrt(self.d_model)
        output = self.transformer_encoder(embedded + position[:, : self.d_model])
        return self.fc2(self.dropout(self.activation(self.fc1(output[:, -1]))))


def build_model(
    name: str,
    window: int,
    hidden: int,
    layers: int,
    heads: int,
    dropout: float,
    observation: str = "full",
) -> nn.Module:
    """Map a batch of (window, 2) histories to a batch of two-coordinate predictions."""
    if observation not in ("full", "angle", "last-angle"):
        raise ValueError("Observation must be 'full', 'angle' or 'last-angle'")
    if name in CONTROLS:
        return FixedPredictor(name == "drift", observation)
    backbone = build_backbone(name, window, hidden, layers, heads, dropout, FEATURES)
    if observation != "full":
        backbone = nn.Sequential(HideAction(window, observation == "last-angle"), backbone)
    return CircularModel(backbone)


def build_backbone(
    name: str, window: int, hidden: int, layers: int, heads: int, dropout: float, features: int
) -> nn.Module:
    """Predict the next feature vector, before any domain-specific encoding or decoding."""
    if name == "linear":
        backbone = nn.Sequential(nn.Flatten(), nn.Linear(window * features, features))
    elif name == "mlp":
        backbone = nn.Sequential(
            nn.Flatten(),
            nn.Linear(window * features, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, features),
        )
    elif name in ("gru", "lstm"):
        cell = nn.GRU if name == "gru" else nn.LSTM
        backbone = RecurrentModel(cell, hidden, layers, dropout, features)
    elif name in CELLS:
        backbone = CellStack(CELLS[name], features, hidden, layers, dropout)
    elif name == "ssm":
        backbone = nn.Sequential(
            nn.Linear(features, hidden),
            *(SelectiveBlock(hidden, dropout) for _ in range(layers)),
            LastStep(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, features),
        )
    elif name == "kan":
        backbone = nn.Sequential(
            nn.Flatten(),
            RBFKANLayer(window * features, hidden),
            nn.Tanh(),
            nn.Dropout(dropout),
            RBFKANLayer(hidden, features),
        )
    elif name == "transformer":
        backbone = TransformerModel(features, hidden, heads, layers, hidden * 4, dropout)
    else:
        raise ValueError(f"Unknown trainable backbone {name!r}")
    return backbone


def match_width(name: str, target: int, config: dict, *, features: int | None = None) -> int:
    """Find the closest attainable parameter count without allocating trial weights."""
    if name in CONTROLS or name == "linear":
        return config["hidden"]
    multiple = config["heads"] if name == "transformer" else 1

    def count(units):
        settings = {**config, "hidden": units * multiple}
        with torch.device("meta"):
            trial = (
                build_model(name, **settings)
                if features is None
                else build_backbone(name, **settings, features=features)
            )
        return sum(p.numel() for p in trial.parameters() if p.requires_grad)

    # At least two features for layers that normalize across their hidden dimension.
    low = high = math.ceil(2 / multiple)
    while count(high) < target:
        low, high = high, 2 * high
    while low + 1 < high:
        middle = (low + high) // 2
        if count(middle) < target:
            low = middle
        else:
            high = middle
    return multiple * min((low, high), key=lambda width: abs(count(width) - target))
