"""
Utility functions for company matching system.
"""

from utils.text_processing import (
    normalize_text_aggressive,
    normalize_text_light,
    generate_ngrams
)
from utils.comparison import print_results, compare_methods

__all__ = [
    'normalize_text_aggressive',
    'normalize_text_light',
    'generate_ngrams',
    'print_results',
    'compare_methods'
]