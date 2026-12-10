"""A counted next-word model: predicts, scores, and generates text. No network."""

from pslm.lm.ngram import BOS, EOS, UNK, WordModel

__all__ = ["BOS", "EOS", "UNK", "WordModel"]
