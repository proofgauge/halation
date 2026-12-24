"""Studio-grade CPU 35mm film emulation and cinema color grading."""

from halation.pipeline import GradeParams, grade_frame
from halation.stocks import STOCKS, get_stock, list_stocks

__all__ = [
    "GradeParams",
    "STOCKS",
    "get_stock",
    "grade_frame",
    "list_stocks",
]

__version__ = "0.1.0"
