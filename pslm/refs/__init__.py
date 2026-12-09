"""Reference sources: any number of dictionaries, thesauri, example sets, idiom lists, phrase books."""

from pslm.refs.registry import KINDS, Source, load_registry, normalised_path
from pslm.refs.lookup import References
from pslm.refs.text import clauses, contains_any, sub_ngrams

__all__ = ["KINDS", "References", "Source", "clauses", "contains_any", "load_registry", "normalised_path", "sub_ngrams"]
