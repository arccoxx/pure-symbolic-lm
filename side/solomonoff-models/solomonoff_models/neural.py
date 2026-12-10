"""Learned stand-ins for a mixture that is too expensive to compute.

The idea (Grau-Moya et al., "Learning Universal Predictors", 2024): sample
programs from the prior, run them, and train a network to predict the next bit
of their outputs under log loss. The predictor that minimises that loss is
exactly the mixture M restricted to the programs sampled. So a network can be
trained toward the mixture without ever summing over programs at prediction
time. What it cannot do is be trained on programs nobody ran: the cost moves
into generating training data, and the halting problem is still there.

Needs PyTorch. Nothing else in the package does.

    model = NeuralPredictor("gru").train(sampler, steps=2000)
    model.fit("010101").predict_proba()

``arch`` picks the network to suit the data:
    "gru" / "transformer"   sequence models: read the whole history
    "mlp"                   reads only the last ``window`` bits
"""

from __future__ import annotations

import random

from .base import SequenceModel, to_bits


def prior_sampler(universal, length: int, seed: int = 0, keep=None):
    """Endless stream of outputs of programs drawn by prior weight from a UniversalMixture's table."""
    rng = random.Random(seed)
    rows = [(w, out) for w, _p, out, _n in universal.table if len(out) >= length and (keep is None or keep(out))]
    weights = [w for w, _ in rows]
    outputs = [out[:length] for _, out in rows]
    while True:
        yield rng.choices(outputs, weights)[0]


class NeuralPredictor(SequenceModel):
    def __init__(self, arch: str = "gru", hidden: int = 64, window: int = 16, layers: int = 2, seed: int = 0,
                 max_length: int = 64):
        import torch
        from torch import nn

        if arch not in ("gru", "transformer", "mlp"):
            raise ValueError("arch must be 'gru', 'transformer' or 'mlp'")
        self.torch, self.arch, self.window, self.max_length = torch, arch, window, max_length
        torch.manual_seed(seed)
        if arch == "gru":
            self.embed = nn.Embedding(3, hidden)                       # 0, 1, start
            self.body = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True)
        elif arch == "transformer":
            self.embed = nn.Embedding(3, hidden)
            self.position = nn.Embedding(max_length + 1, hidden)
            layer = nn.TransformerEncoderLayer(hidden, 4, hidden * 2, dropout=0.0, batch_first=True)
            self.body = nn.TransformerEncoder(layer, layers)
        else:
            self.body = nn.Sequential(nn.Linear(2 * window, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.head = nn.Linear(hidden, 1)
        self.modules = [m for m in (getattr(self, "embed", None), getattr(self, "position", None), self.body, self.head)
                        if m is not None]
        self.reset()

    # ---- network ---------------------------------------------------------

    def parameters(self):
        return [p for m in self.modules for p in m.parameters()]

    def _logits(self, batch):
        """batch: LongTensor [B, T] of bits. Returns logits [B, T+1]: entry t predicts bit t from bits before it."""
        torch = self.torch
        b, t = batch.shape
        if self.arch == "mlp":
            w = self.window
            signed = torch.cat([torch.zeros(b, w), batch.float() * 2 - 1], dim=1)          # 0 = before the start
            seen = torch.cat([torch.zeros(b, w), torch.ones(b, t)], dim=1)
            frames = torch.stack([torch.cat([signed[:, i:i + w], seen[:, i:i + w]], dim=1) for i in range(t + 1)], dim=1)
            return self.head(self.body(frames)).squeeze(-1)
        tokens = torch.cat([torch.full((b, 1), 2, dtype=torch.long), batch], dim=1)
        x = self.embed(tokens)
        if self.arch == "gru":
            x, _ = self.body(x)
        else:
            x = x + self.position(torch.arange(t + 1))
            mask = torch.triu(torch.full((t + 1, t + 1), float("-inf")), diagonal=1)
            x = self.body(x, mask=mask)
        return self.head(x).squeeze(-1)

    def train(self, sampler, steps: int = 2000, batch: int = 128, lr: float = 3e-3, log=None):
        """Train on sequences from ``sampler`` (an iterator of equal-length bit lists) under log loss."""
        torch = self.torch
        optimiser = torch.optim.Adam(self.parameters(), lr=lr)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        for step in range(1, steps + 1):
            data = torch.tensor([next(sampler) for _ in range(batch)], dtype=torch.long)
            loss = loss_fn(self._logits(data)[:, :-1], data.float())
            optimiser.zero_grad(); loss.backward(); optimiser.step()
            if log and step % log == 0:
                print(f"  step {step}: {loss.item() / 0.6931:.4f} bits per bit", flush=True)
        self.reset()
        return self

    def batch_bits(self, sequences) -> list[float]:
        """Code length in bits of each sequence (all the same length), in one pass."""
        torch = self.torch
        data = torch.tensor([to_bits(s) for s in sequences], dtype=torch.long)
        with torch.no_grad():
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                self._logits(data)[:, :-1], data.float(), reduction="none")
        return (loss.sum(dim=1) / 0.6931471805599453).tolist()

    # ---- SequenceModel ---------------------------------------------------

    def reset(self) -> None:
        self.history: list[int] = []

    def update(self, bit: int) -> None:
        self.history.append(int(bit))

    def p_one(self) -> float:
        torch = self.torch
        data = torch.tensor([self.history], dtype=torch.long).reshape(1, len(self.history))
        with torch.no_grad():
            return float(torch.sigmoid(self._logits(data)[0, -1]))
