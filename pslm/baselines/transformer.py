"""Tiny transformer that emits the same tokens as the MLP decoder.

The encoder is a one-layer torch TransformerEncoder over characters. A linear
head then predicts the next output token. DistilGPT2 is not downloaded.
"""

from __future__ import annotations

from pslm.baselines.seq import split_gold


class TinyTransformer:
    name = "tiny_transformer"

    def __init__(self):
        self.available = False
        self.reason = "torch not installed"
        self.torch = None
        self.models = {}
        try:
            import torch
            import torch.nn as nn
        except Exception as exc:  # noqa: BLE001
            self.reason = f"torch not installed ({exc.__class__.__name__})"
            return
        self.torch = torch
        self.nn = nn
        self.available = True
        self.reason = ""

    def parameter_count(self) -> int:
        total = 0
        for model, _vocab in self.models.values():
            total += sum(int(param.detach().numel()) for param in model.parameters())
        return total

    def fit(self, rows: list[dict]) -> None:
        if not self.available:
            return
        grouped: dict[str, list[dict]] = {}
        for row in rows:
            grouped.setdefault(row["task"], []).append(row)
        for task, task_rows in grouped.items():
            self.models[task] = self._fit_task(task, task_rows)

    def predict(self, task: str, text: str) -> str:
        if task not in self.models:
            return "unknown"
        model, vocab = self.models[task]
        torch = self.torch
        stoi = {token: index for index, token in enumerate(vocab)}
        limit = 1 if task in {"phrasebook", "ontology"} else 12
        prev = stoi["BOS"]
        produced = []
        model.eval()
        with torch.no_grad():
            encoded = torch.tensor([_chars(text)], dtype=torch.long)
            pooled = model.encode(encoded)
            for _ in range(limit):
                logits = model.next(pooled, torch.tensor([prev]))
                if not produced and task not in {"phrasebook", "ontology"}:
                    logits = logits.clone()
                    logits[0, vocab.index("EOS")] = -1e9
                choice = int(logits.argmax(dim=-1)[0])
                token = vocab[choice]
                if token == "EOS":
                    break
                produced.append(token)
                prev = choice
                if task in {"phrasebook", "ontology"}:
                    break
        if not produced or produced == ["unknown"]:
            return "unknown"
        if task == "word-composition":
            parts = [token for token in produced if token != "+"]
            return "+".join(parts) if parts else "unknown"
        if task in {"phrasebook", "ontology"}:
            return produced[0]
        return " ".join(produced)

    def _fit_task(self, task: str, rows: list[dict]):
        torch = self.torch
        nn = self.nn
        torch.manual_seed(0)
        vocab = ["EOS", "unknown", "BOS", "+"]
        for row in rows:
            for token in split_gold(task, row["gold"]):
                if token not in vocab:
                    vocab.append(token)
        model = _NextToken(nn, vocab_size=len(vocab))
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        loss_fn = nn.CrossEntropyLoss()
        stoi = {token: index for index, token in enumerate(vocab)}
        model.train()
        for _epoch in range(6):
            opt.zero_grad()
            losses = []
            for row in rows:
                tokens = split_gold(task, row["gold"]) + ["EOS"]
                encoded = torch.tensor([_chars(row["input"])], dtype=torch.long)
                pooled = model.encode(encoded)
                prev = stoi["BOS"]
                step_losses = []
                for token in tokens:
                    logits = model.next(pooled, torch.tensor([prev]))
                    target = torch.tensor([stoi[token]])
                    step_losses.append(loss_fn(logits, target))
                    prev = stoi[token]
                losses.append(torch.stack(step_losses).mean())
            loss = torch.stack(losses).mean()
            loss.backward()
            opt.step()
        model.eval()
        return model, vocab


def hf_status() -> dict:
    import os

    name = os.environ.get("PSLM_HF_MODEL", "distilgpt2")
    try:
        import transformers  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return {
            "model": name,
            "pin": "not downloaded",
            "reason": f"transformers not installed ({exc.__class__.__name__})",
            "skipped": True,
        }
    return {"model": name, "pin": "not downloaded", "reason": "pretrained download disabled", "skipped": True}


def _chars(text: str, width: int = 16) -> list[int]:
    ids = [(ord(char) % 29) + 1 for char in text.lower()[:width]]
    if not ids:
        ids = [1]
    return ids + [0] * (width - len(ids))


class _NextToken:
    def __new__(cls, nn, vocab_size: int):
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                dim = 32
                self.embed = nn.Embedding(30, dim)
                layer = nn.TransformerEncoderLayer(
                    d_model=dim, nhead=4, dim_feedforward=64, batch_first=True, dropout=0.0
                )
                self.encoder = nn.TransformerEncoder(layer, num_layers=1)
                self.prev = nn.Embedding(vocab_size, dim)
                self.out = nn.Linear(dim * 2, vocab_size)

            def encode(self, tokens):
                return self.encoder(self.embed(tokens)).mean(dim=1)

            def next(self, pooled, prev_id):
                import torch

                return self.out(torch.cat([pooled, self.prev(prev_id)], dim=-1))

        return Net()
