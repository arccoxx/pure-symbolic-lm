"""Computable models from Claude Shannon's work. See README.md."""

from .channel import (Hamming74, awgn_capacity, bec_capacity, bsc_capacity, capacity, one_time_pad,
                      simulate_repetition, sinc_reconstruct, transmit, unicity_distance)
from .coding import (average_length, decode, encode, huffman_code, kraft_sum, shannon_code, shannon_fano_code,
                     shannon_lengths)
from .machines import Contact, MindReader, Theseus, equivalent, minimax, parallel, series, switch
from .measures import (binary_entropy, conditional_entropy, cross_entropy, entropy, joint_entropy, kl_divergence,
                       mutual_information)
from .source import NGramSource, guess_counts, guessing_entropy_bounds

__version__ = "0.1.0"
