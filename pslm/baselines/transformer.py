"""Tiny transformer baseline trained on the train split.

Uses PyTorch when it imports. A missing torch install is a skipped baseline,
not a crash. DistilGPT2 is not downloaded; this is the small trained model
named in the benchmark mandate. An optional pretrained hook is recorded as
skipped unless PSLM_HF_MODEL is set and transformers imports.
"""

from __future__ import annotations

import hashlib


class TinyTransformer:
    name = "tiny_transformer"

    def __init__(self):
        self.available = False
        self.reason = "torch not installed"
        self.model = None
        self.labels = ["unknown"]
        self.stoi = {}
        try:
            import torch
            import torch.nn as nn
        except Exception as exc:  # noqa: BLE001
            self.reason = f"torch not installed ({exc.__class__.__name__})"
            self.torch = None
            return
        self.torch = torch
        self.nn = nn
        self.available = True
        self.reason = ""

    def parameter_count(self) -> int:
        if self.model is None:
            return 0
        return sum(int(p.detach().numel()) for p in self.model.parameters())

    def fit(self, rows: list[dict]) -> None:
        if not self.available:
            return
        torch = self.torch
        nn = self.nn
        torch.manual_seed(0)
        labels = ["unknown"]
        chars = {"<pad>": 0}
        for row in rows:
            if row["gold"] not in labels:
                labels.append(row["gold"])
            for ch in row["input"].lower():
                if ch not in chars:
                    chars[ch] = len(chars)
        self.labels = labels
        self.stoi = chars
        dim = 32
        model = _Net(nn, len(chars), dim, len(labels))
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        loss_fn = nn.CrossEntropyLoss()
        xs, ys = [], []
        for row in rows:
            xs.append(_encode(chars, row["input"]))
            ys.append(labels.index(row["gold"]))
        x = torch.tensor(xs, dtype=torch.long)
        y = torch.tensor(ys, dtype=torch.long)
        model.train()
        for _ in range(8):
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        model.eval()
        self.model = model

    def predict(self, task: str, text: str) -> str:
        del task
        if not self.available or self.model is None:
            return "unknown"
        torch = self.torch
        with torch.no_grad():
            encoded = torch.tensor([_encode(self.stoi, text)], dtype=torch.long)
            pred = int(self.model(encoded).argmax(dim=-1)[0])
        return self.labels[pred]


class _Net:
    def __new__(cls, nn, n_chars, dim, n_labels):
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(n_chars, dim)
                layer = nn.TransformerEncoderLayer(
                    d_model=dim, nhead=4, dim_feedforward=64, batch_first=True, dropout=0.0
                )
                self.encoder = nn.TransformerEncoder(layer, num_layers=1)
                self.out = nn.Linear(dim, n_labels)

            def forward(self, tokens):
                hidden = self.encoder(self.embed(tokens))
                pooled = hidden.mean(dim=1)
                return self.out(pooled)

        return Net()


def _encode(stoi: dict, text: str, width: int = 16) -> list[int]:
    ids = [stoi.get(ch, 0) for ch in text.lower()[:width]]
    if not ids:
        ids = [0]
    ids = ids[:width]
    return ids + [0] * (width - len(ids))


def hf_status() -> dict:
    """Pretrained HF baselines stay optional. Record why they did not run."""
    import os

    name = os.environ.get("PSLM_HF_MODEL", "distilgpt2")
    try:
        import transformers  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return {
            "model": name,
            "skipped": True,
            "reason": f"transformers not installed ({exc.__class__.__name__})",
            "pin": "distilgpt2 would be used with transformers==pinned-at-runtime",
        }
    return {"model": name, "skipped": True, "reason": "pretrained download not enabled in the default bench"}


def stable_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
