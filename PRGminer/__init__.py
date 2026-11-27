"""
PRGminer: Deep Neural Network-Based Plant Resistance Gene Prediction
Author: Naveen Duhan (naveen.duhan@usu.edu)

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

# Suppress pkg_resources deprecation warning emitted by tensorboard at import time.
import warnings as _warnings

_warnings.filterwarnings("ignore", message=".*pkg_resources.*", category=UserWarning)
_warnings.filterwarnings("ignore", message=".*pkg_resources.*", category=DeprecationWarning)

__version__ = "0.2.0"
__author__ = "Naveen Duhan"
__email__ = "naveen.duhan@usu.edu"
__license__ = "GPL-3.0"
__citation__ = """
@article{Duhan2025PRGminer,
    author = {Duhan, Naveen and Kaundal, Rakesh},
    title = {PRGminer: harnessing deep learning for the prediction of resistance genes involved in plant defense mechanisms},
    journal = {Frontiers in Plant Science},
    volume = {16},
    pages = {1411525},
    year = {2025},
    doi = {10.3389/fpls.2025.1411525}
}
"""

from .model import PRGPredictor
from .sequence import SequenceProcessor
from .utils import (
    get_version,
    load_config,
    save_predictions,
    setup_logging,
    validate_input_file,
)

__all__ = [
    "PRGPredictor",
    "SequenceProcessor",
    "load_config",
    "save_predictions",
    "validate_input_file",
    "setup_logging",
    "get_version",
]
