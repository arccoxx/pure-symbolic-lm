"""Working models from the people of the 1956 Dartmouth summer project. See README.md."""

from .ashby import Homeostat
from .holland import genetic_search
from .mccarthy import Lisp, lisp, parse
from .more import Result, evaluate, parse_formula, prove, show
from .neurons import HebbianMemory, MazeReinforcer, Perceptron, threshold_unit
from .newell_simon import GPS, Operator
from .samuel import SelfPlayLearner, TicTacToe
from .selfridge import Pandemonium, grid_features

__version__ = "0.1.0"
__all__ = ["GPS", "HebbianMemory", "Homeostat", "Lisp", "MazeReinforcer", "Operator", "Pandemonium", "Perceptron",
           "SelfPlayLearner", "TicTacToe", "evaluate", "genetic_search", "grid_features", "lisp", "parse", "parse_formula",
           "prove", "show", "threshold_unit"]
