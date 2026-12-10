"""Channels: capacity, a real error-correcting code, sampling, and secrecy.

- ``capacity`` computes the capacity of any discrete memoryless channel
  (Blahut-Arimoto iteration, 1972, for Shannon's 1948 definition).
- ``bsc_capacity``, ``bec_capacity``, ``awgn_capacity`` are the closed forms.
- ``Hamming74`` is the code Shannon cites in section 17 of the 1948 paper.
- ``simulate_repetition`` shows what coding buys on a noisy channel.
- ``sinc_reconstruct`` is the sampling theorem (Shannon 1949).
- ``one_time_pad`` and ``unicity_distance`` are from "Communication Theory of
  Secrecy Systems" (1949).
"""

from __future__ import annotations

import math
import random

from .measures import binary_entropy


def bsc_capacity(flip: float) -> float:
    return 1.0 - binary_entropy(flip)


def bec_capacity(erase: float) -> float:
    return 1.0 - erase


def awgn_capacity(bandwidth_hz: float, signal_to_noise: float) -> float:
    """Shannon-Hartley: C = B log2(1 + S/N), in bits per second."""
    return bandwidth_hz * math.log2(1.0 + signal_to_noise)


def capacity(channel, iterations: int = 2000, tolerance: float = 1e-12) -> tuple[float, list[float]]:
    """Capacity in bits per use and the input distribution that achieves it. ``channel[x][y]`` = P(y | x)."""
    n_in, n_out = len(channel), len(channel[0])
    p = [1.0 / n_in] * n_in
    lower = 0.0
    for _ in range(iterations):
        q = [sum(p[x] * channel[x][y] for x in range(n_in)) for y in range(n_out)]
        d = [sum(channel[x][y] * math.log2(channel[x][y] / q[y]) for y in range(n_out) if channel[x][y] > 0)
             for x in range(n_in)]
        lower, upper = sum(p[x] * d[x] for x in range(n_in)), max(d)
        if upper - lower < tolerance:
            break
        weights = [p[x] * 2.0 ** d[x] for x in range(n_in)]
        total = sum(weights)
        p = [w / total for w in weights]
    return lower, p


class Hamming74:
    """Four data bits in seven, any single error corrected."""

    G = [[1, 0, 0, 0, 1, 1, 0], [0, 1, 0, 0, 1, 0, 1], [0, 0, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]]
    H = [[1, 1, 0, 1, 1, 0, 0], [1, 0, 1, 1, 0, 1, 0], [0, 1, 1, 1, 0, 0, 1]]

    def encode(self, bits) -> list[int]:
        bits = list(bits)
        if len(bits) % 4:
            raise ValueError("length must be a multiple of 4")
        out = []
        for i in range(0, len(bits), 4):
            block = bits[i:i + 4]
            out += [sum(block[k] * self.G[k][j] for k in range(4)) % 2 for j in range(7)]
        return out

    def decode(self, bits) -> list[int]:
        bits = list(bits)
        out = []
        for i in range(0, len(bits), 7):
            block = bits[i:i + 7]
            syndrome = [sum(self.H[r][j] * block[j] for j in range(7)) % 2 for r in range(3)]
            if any(syndrome):
                for j in range(7):
                    if [self.H[r][j] for r in range(3)] == syndrome:
                        block[j] ^= 1
                        break
            out += block[:4]
        return out


def transmit(bits, flip: float, rng) -> list[int]:
    """A binary symmetric channel."""
    return [b ^ (rng.random() < flip) for b in bits]


def simulate_repetition(flip: float, repeats: int, n_bits: int = 20000, seed: int = 0) -> dict:
    """Send each bit ``repeats`` times and take a majority vote. Rate falls as 1/repeats; errors fall too."""
    rng = random.Random(seed)
    errors = 0
    for _ in range(n_bits):
        ones = sum(rng.random() >= flip for _ in range(repeats))        # sending a 1
        errors += ones * 2 < repeats or (ones * 2 == repeats and rng.random() < 0.5)
    return {"rate": 1 / repeats, "bit_error_rate": errors / n_bits, "capacity": bsc_capacity(flip)}


def sinc_reconstruct(samples, sample_rate: float, t: float) -> float:
    """Value at time ``t`` of the band-limited signal through ``samples`` taken at ``sample_rate``."""
    total = 0.0
    for n, value in enumerate(samples):
        x = math.pi * (t * sample_rate - n)
        total += value * (1.0 if abs(x) < 1e-12 else math.sin(x) / x)
    return total


def one_time_pad(data: bytes, key: bytes) -> bytes:
    """Perfect secrecy when the key is random, as long as the message, and used once. The same call decrypts."""
    if len(key) < len(data):
        raise ValueError("the key must be at least as long as the message")
    return bytes(d ^ k for d, k in zip(data, key))


def unicity_distance(key_bits: float, redundancy_bits_per_symbol: float) -> float:
    """Symbols of ciphertext after which a cipher has, on average, one sensible decryption: H(K) / D."""
    return key_bits / redundancy_bits_per_symbol
