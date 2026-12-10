# shannon-models

Claude Shannon's models, runnable: the measures, the language sources, the codes, the channels, and the machines he built.

## Report

**Entropy is a number you can measure from text.** Shannon's series of approximations to English, trained on 7,700 characters and scored on the next 5,000:

| letters of context | bits per letter on the training text | bits per letter on new text | sample |
|---:|---:|---:|---|
| 0 | 4.12 | 4.12 | `etn oycnrudsnpsa htuuoh su so y pdoiewte` |
| 1 | 3.41 | 3.64 | `ablamesa son s inumbonrs thed phed son av` |
| 2 | 2.32 | 4.05 | `rom prefin ned wo ininumbolon orts ner t` |
| 3 | 1.26 | 5.88 | `eme neural opedit eithe style wholog docs` |
| 5 | 0.39 | 7.53 | `symbolic language model the rules aligned` |

The samples look more like English as the context grows, as in the 1948 paper. The middle columns show what the paper's samples cannot: on the training text the model looks better and better, and on new text it gets worse after one letter of context, because 7,700 characters cannot support longer histories. A model's score on its own training text is not its entropy. (Unseen events are charged at a fixed floor probability so the new-text score is finite.)

**The guessing game.** Shannon's 1951 method bounds the entropy of text from how many guesses a predictor needs per letter. With the two-letter model as the guesser on new text the bounds are 2.19 to 3.25 bits per letter. Shannon's human subjects, who know English, got about 0.6 to 1.3.

**Codes.** For that text the entropy of single letters is 4.122 bits. Average code lengths: Shannon's code 4.649, Fano's 4.195, Huffman's 4.160. All sit between H and H + 1, as the source coding theorem says they must.

**Noise.** On a channel that flips 10% of bits the capacity is 0.531 bits per use. Repeating each bit 1, 3, 5, 9 times gives error rates of 10.1%, 2.8%, 0.8%, 0.1% at rates 1, 1/3, 1/5, 1/9. Repetition buys reliability by giving up rate, far below capacity. Hamming's (7,4) code at 2% noise cuts the error rate from 2.0% to 0.36% at rate 4/7. The theorem says codes exist that do much better; these are the simplest ones.

**In the synthesis frame.** Shannon's limits are the clearest case of a bound that no construction can pass and that good constructions can approach. Capacity is computed here for any channel by an iteration, exactly, without searching over codes. That is the pattern that works: find the quantity that summarises all possible schemes and compute that, instead of enumerating schemes.

**On Weaver.** Warren Weaver wrote the introduction to the 1949 book and the 1949 memorandum that started machine translation. He proposed directions and no models, so there is nothing of his to implement. His three levels (was the symbol received, was the meaning received, did it have the intended effect) are a useful check on any language model: everything in this package is level one.

## Install

    pip install -e side/shannon-models      # standard library only

## Use

```python
from shannon_models import *

entropy("hello world")                         # bits per symbol, from samples
entropy({"a": 0.5, "b": 0.25, "c": 0.25})      # or from a distribution
mutual_information(xs, ys)

src = NGramSource(order=3).fit(open("book.txt").read())
src.generate(200, seed=1)                      # Shannon's third-order approximation
src.entropy_rate()
NGramSource(order=1).fit(text.split()).generate(20)      # word-level

code = huffman_code(message)                   # or shannon_code, shannon_fano_code
bits = encode(message, code); decode(bits, code)

capacity([[0.9, 0.1], [0.2, 0.8]])             # (bits per use, best input distribution), any channel
h = Hamming74(); h.decode(h.encode([1, 0, 1, 1]))
awgn_capacity(bandwidth_hz=3000, signal_to_noise=1000)   # 29,902 bits per second

machine = MindReader()                         # the penny-matching machine
guess = machine.predict(); machine.update(what_the_person_chose)

mouse = Theseus(4, 4, walls=[((0, 0), (1, 0))])
mouse.explore((0, 0), (3, 3)); mouse.run((0, 0), (3, 3))

x, y = switch("x"), switch("y")
equivalent(~series(x, y), parallel(~x, ~y), "xy")        # True: De Morgan, in relays
```

Tests: `python -m unittest discover -s tests`.

## What is here

| idea | where | source |
|---|---|---|
| Entropy, joint and conditional entropy, mutual information | `measures.py` | Shannon 1948 |
| Approximations to English | `NGramSource` | Shannon 1948, section 3 |
| Entropy of English by guessing | `guess_counts`, `guessing_entropy_bounds` | Shannon 1951 |
| Shannon and Fano codes; Huffman for comparison | `coding.py` | Shannon 1948; Fano 1949; Huffman 1952 |
| Capacity of any discrete channel | `capacity` | Shannon 1948; algorithm of Blahut and Arimoto 1972 |
| Band-limited Gaussian channel | `awgn_capacity` | Shannon 1949 |
| Hamming (7,4) | `Hamming74` | Hamming, as cited in Shannon 1948 |
| Sampling theorem | `sinc_reconstruct` | Shannon 1949 |
| Perfect secrecy, unicity distance | `one_time_pad`, `unicity_distance` | Shannon 1949 |
| Relay circuits as Boolean algebra | `switch`, `series`, `parallel`, `equivalent` | Shannon 1937 |
| Mind-reading machine | `MindReader` | Shannon 1953, after Hagelbarger |
| Maze-solving mouse | `Theseus` | Shannon 1950 to 1952 |
| Game-tree search | `minimax` | Shannon 1950 |

## What is not here

Rate-distortion theory, network information theory, the juggling theorem, the Ultimate Machine, and his work on reliable circuits from unreliable relays with Moore. `MindReader` follows the published description of the machine's memory (eight situations, repeat-twice rule); the original's exact wiring is not reproduced. The mouse's exploration rule is a simple one that reaches the goal, and `run` then follows what it remembered.
