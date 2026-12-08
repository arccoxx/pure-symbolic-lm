# pure-symbolic-lm
A pure symbolic language model with zero learned components: letters, phonemes, words, phrasebooks, thesauri and a ConceptNet-style ontology. Frozen deterministic core, auditable rule traces.

## How big the knowledge layers actually are

A measured pass over the public sources is in [SIZE_ESTIMATE.md](SIZE_ESTIMATE.md). The short version: the 1976 English letter-to-sound rules are 8,453 bytes, and eSpeak-ng's English rules are 162 KB. A dictionary of definitions is not "kilobytes" (a top-5,000-word Webster slice is 781 KB; full Wiktextract English is 3.43 GB uncompressed, 534 MB gzip). An encyclopedia is not 1 MB (Simple English Wikipedia cleaned leads are 124 MB of text; the Wikidata dump is 97 GiB compressed and was not decompressed). The full one-source-per-layer stack is about 1.33 GiB even before Wikidata, which is well over 10 MB. A pruned stack that does fit is described in that document. Numbers are appended to `benchmarks/size_measurements.jsonl` and are not rewritten.
