"""
Company matching implementations.

This package contains various strategies for matching company names:
- CompanyMatcher: Basic fuzzy matching
- IndexedCompanyMatcher: N-gram indexed fuzzy matching
- TransformerCompanyMatcher: Semantic similarity using transformers
"""

from matchers.company_matcher import CompanyMatcher
from matchers.indexed_company_matcher import IndexedCompanyMatcher

# Conditionally import transformer matcher
try:
    from matchers.transformer_company_matcher import TransformerCompanyMatcher, TRANSFORMERS_AVAILABLE
except ImportError:
    TRANSFORMERS_AVAILABLE = False

__all__ = [
    'CompanyMatcher',
    'IndexedCompanyMatcher',
    'TransformerCompanyMatcher',
    'TRANSFORMERS_AVAILABLE'
]