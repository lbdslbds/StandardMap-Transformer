"""Memory-efficient mini-batches and validation-based checkpoint selection."""

import math
from collections.abc import Iterator
from itertools import count, islice

import torch
from torch import Tensor, nn


class WindowBatches:
    """Keep one copy of each trajectory. Gather only the current mini-batch of windows."""

    def __init__(
        self, data: Tensor, window: int, batch_size: int, *, shuffle_seed: int | None = None
    ):
        if data.ndim != 3 or not len(data) or not 0 < window < data.size(1) or batch_size < 1:
            raise ValueError(
                "Expected nonempty trajectories longer than the window and batch size >= 1"
            )
        self.windows = data.unfold(1, window + 1, 1).transpose(-1, -2)
        self.batch_size = batch_size
        self.generator = None
        if shuffle_seed is not None:
            self.generator = torch.Generator().manual_seed(shuffle_seed)

    def __len__(self) -> int:
        return math.ceil(self.windows.size(0) * self.windows.size(1) / self.batch_size)

    def __iter__(self) -> Iterator[tuple[Tensor, Tensor]]:
        per_traj = self.windows.size(1)
        count = len(self.windows) * per_traj
        order = (
            torch.arange(count)
            if self.generator is None
            else torch.randperm(count, generator=self.generator)
        )
        # Generate permutations on the CPU for identical sample order on every backend.
        # Move only two compact index vectors per epoch, never all overlapping windows.
        rows = (order // per_traj).to(self.windows.device)
        starts = (order % per_traj).to(self.windows.device)
        for row, start in zip(
            rows.split(self.batch_size), starts.split(self.batch_size), strict=True
        ):
            batch = self.windows[row, start]
            yield batch[:, :-1], batch[:, -1]


def _epoch(model, batches, criterion, device, optimizer=None) -> float:
    training = optimizer is not None
    model.train(training)
    total = torch.zeros((), device=device)
    samples = 0
    with torch.set_grad_enabled(training):
        for history, target in batches:
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(history.to(device)), target.to(device))
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            total += loss.detach() * len(target)
            samples += len(target)
    if not samples:
        raise ValueError("An epoch needs at least one sample")
    mean_loss = total.item() / samples
    if not math.isfinite(mean_loss):
        raise FloatingPointError("Non-finite loss. Try a smaller learning rate.")
    return mean_loss


def selection_rounds(stop: int, interval: int) -> range:
    """One-based eligible epochs. An early diagnostic never affects later selection."""
    if stop < 1 or interval < 1:
        raise ValueError("Training length and selection interval must be positive")
    stride = interval if stop >= interval else 1
    return range(stride, stop + 1, stride)


def best_validation_epoch(losses, interval: int) -> int:
    return min(selection_rounds(len(losses), interval), key=lambda epoch: losses[epoch - 1])


def validation_epochs(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    device,
    *,
    selection_interval=1,
):
    """Yield immutable validation-best snapshots for epoch or elapsed-time budgets."""
    if selection_interval < 1:
        raise ValueError("Selection interval must be positive")
    best_loss = math.inf
    for epoch in count(1):
        train_loss = _epoch(model, train_loader, criterion, device, optimizer)
        val_loss = _epoch(model, val_loader, criterion, device)
        scheduled = epoch % selection_interval == 0
        # Early checkpoints are provisional. Start a fresh comparison at the first full
        # interval, so both datasets have the same opportunities at matched update counts.
        if epoch == selection_interval:
            best_loss = math.inf
        if (scheduled or epoch < selection_interval) and val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if scheduler is not None and scheduled:
            scheduler.step(val_loss)
        yield epoch, train_loss, val_loss, best_epoch, best_state


def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    epochs,
    device,
    *,
    quiet=False,
    checkpoints=None,
    on_epoch=None,
    selection_interval=1,
):
    """Restore validation-best weights and optionally retain the best so far at given epochs."""
    if epochs <= 0:
        raise ValueError("Epochs must be positive")
    train_losses, val_losses = [], []
    stream = validation_epochs(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        scheduler,
        device,
        selection_interval=selection_interval,
    )
    for epoch, train_loss, val_loss, _, best_state in islice(stream, epochs):
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        if checkpoints is not None and epoch in checkpoints:
            checkpoints[epoch] = best_state
        if on_epoch:
            on_epoch(epoch)
        if not quiet:
            print(
                f"  epoch {epoch:>3}/{epochs}  train {train_loss:.6f}  val {val_loss:.6f}",
                flush=True,
            )
    model.load_state_dict(best_state)
    return train_losses, val_losses
