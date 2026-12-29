"""Small, accelerator-independent sequence models. Equations and adaptations in README."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class LTCCell(nn.Module):
    """Fused semi-implicit LTC step (Hasani et al., Eq. 3) with positive total decay."""

    def __init__(self, inputs: int, hidden: int, substeps: int = 2):
        super().__init__()
        self.conductance = nn.Linear(inputs + hidden, hidden)
        self.log_leak = nn.Parameter(torch.zeros(hidden))
        self.reversal = nn.Parameter(torch.ones(hidden))
        self.substeps = substeps

    def forward(self, x: Tensor, state: Tensor, elapsed: float = 1.0) -> Tensor:
        dt = elapsed / self.substeps
        # tanh gives a signed synaptic drive. Keeping 1/tau > 1 ensures 1/tau + g > 0.
        leak = 1 + F.softplus(self.log_leak)
        for _ in range(self.substeps):
            g = self.conductance(torch.cat((x, state), dim=-1)).tanh()
            state = (state + dt * g * self.reversal) / (1 + dt * (leak + g))
        return state


class CfCCell(nn.Module):
    """Closed-form continuous-time gating (Hasani et al., Eq. 10)."""

    def __init__(self, inputs: int, hidden: int):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(inputs + hidden, hidden), nn.SiLU())
        self.heads = nn.Linear(hidden, hidden * 3)

    def forward(self, x: Tensor, state: Tensor, elapsed: float = 1.0) -> Tensor:
        features = self.shared(torch.cat((x, state), dim=-1))
        rate, first, second = self.heads(features).chunk(3, dim=-1)
        gate = torch.sigmoid(-rate * elapsed)
        return gate * first.tanh() + (1 - gate) * second.tanh()


class MinGRUCell(nn.Module):
    """Sequential form of minGRU, with no state in the update gate or candidate."""

    def __init__(self, inputs: int, hidden: int):
        super().__init__()
        self.projection = nn.Linear(inputs, 2 * hidden)

    def forward(self, x: Tensor, state: Tensor) -> Tensor:
        gate, candidate = self.projection(x).chunk(2, dim=-1)
        return torch.lerp(state, candidate, gate.sigmoid())


class CellStack(nn.Module):
    """Stack time-discrete or continuous-time cells with one unit between observations."""

    def __init__(self, cell, features: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.hidden = hidden
        self.cells = nn.ModuleList(cell(hidden if i else features, hidden) for i in range(layers))
        self.dropout = nn.Dropout(dropout)
        self.readout = nn.Sequential(
            nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, features)
        )

    def forward(self, sequence: Tensor) -> Tensor:
        for index, cell in enumerate(self.cells):
            if index:
                sequence = self.dropout(sequence)
            state = sequence.new_zeros(len(sequence), self.hidden)
            outputs = []
            for x in sequence.unbind(dim=1):
                state = cell(x, state)
                outputs.append(state)
            sequence = torch.stack(outputs, dim=1)
        return self.readout(sequence[:, -1])


class SelectiveBlock(nn.Module):
    """Mamba-inspired S6 block with a causal convolution and explicit diagonal scan."""

    def __init__(self, hidden: int, dropout: float, states: int = 8):
        super().__init__()
        self.states = states
        self.norm = nn.LayerNorm(hidden)
        self.project = nn.Linear(hidden, 2 * hidden)
        self.local = nn.Conv1d(hidden, hidden, 3, groups=hidden, padding=2)
        self.select = nn.Linear(hidden, hidden + 2 * states)
        self.log_a = nn.Parameter(torch.arange(1, states + 1).float().log().repeat(hidden, 1))
        self.skip = nn.Parameter(torch.ones(hidden))
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.Dropout(dropout))

    def forward(self, x: Tensor) -> Tensor:
        signal, gate = self.project(self.norm(x)).chunk(2, dim=-1)
        u = F.silu(self.local(signal.transpose(1, 2))[..., : x.size(1)].transpose(1, 2))
        delta, b, c = self.select(u).split((x.size(-1), self.states, self.states), dim=-1)
        delta = F.softplus(delta)
        decay = torch.exp(-delta.unsqueeze(-1) * self.log_a.exp())
        drive = (u * delta).unsqueeze(-1) * b.unsqueeze(-2)
        state = x.new_zeros(len(x), x.size(-1), self.states)
        outputs = []
        for a_t, b_t, c_t in zip(decay.unbind(1), drive.unbind(1), c.unbind(1), strict=True):
            state = a_t * state + b_t
            outputs.append((state * c_t.unsqueeze(1)).sum(dim=-1))
        y = torch.stack(outputs, dim=1) + self.skip * u
        return x + self.out(y * F.silu(gate))


class RBFKANLayer(nn.Module):
    """Learn additive edge functions with a shared Gaussian grid and trainable bandwidth."""

    def __init__(self, inputs: int, outputs: int, grid: int = 8):
        super().__init__()
        self.register_buffer("centers", torch.linspace(-1, 1, grid))
        self.log_width = nn.Parameter(torch.tensor(math.log(2 / (grid - 1))))
        self.basis = nn.Linear(inputs * grid, outputs, bias=False)
        self.base = nn.Linear(inputs, outputs)

    def forward(self, x: Tensor) -> Tensor:
        distance = (x.unsqueeze(-1) - self.centers) / self.log_width.exp().clamp_min(1e-4)
        rbf = torch.exp(-distance.square()).flatten(-2)
        return self.base(F.silu(x)) + self.basis(rbf)
