"""
Text normalization utilities for company name matching.

This module provides standardized text processing functions used across
different matching strategies.
"""

import re
import unicodedata


def normalize_text_aggressive(text: str) -> str:
    """
    Aggressively normalize text for fuzzy matching.
    
    Removes company suffixes (Ltd, LLC, etc.), special characters,
    and normalizes unicode characters to ASCII.
    
    Args:
        text (str): Raw company name text
        
    Returns:
        str: Normalized text suitable for fuzzy matching
    """
    if not text:
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Normalize unicode characters to ASCII
    text = unicodedata.normalize('NFKD', text)
    text = text.encode('ASCII', 'ignore').decode('ASCII')
    
    # Remove common company suffixes
    suffixes = [
        r'\blimited\b', r'\bltd\.?\b', r'\bplc\b', r'\bllc\b', 
        r'\binc\.?\b', r'\bcorp\.?\b', r'\bcorporation\b'
    ]
    for suffix in suffixes:
        text = re.sub(suffix, '', text)
    
    # Remove all non-alphanumeric characters except spaces
    text = re.sub(r'[^a-z0-9\s]', '', text)
    
    # Normalize whitespace
    text = ' '.join(text.split())
    
    return text.strip()


def normalize_text_light(text: str) -> str:
    """
    Lightly normalize text for semantic matching.
    
    Preserves more information than aggressive normalization,
    suitable for transformer-based models that benefit from context.
    
    Args:
        text (str): Raw company name text
        
    Returns:
        str: Lightly normalized text
    """
    if not text:
        return ""
    
    # Only normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()


def generate_ngrams(text: str, n: int = 3) -> set:
    """
    Generate character n-grams from text.
    
    Adds padding spaces before and after text to capture
    beginning and ending patterns.
    
    Args:
        text (str): Input text
        n (int): Size of n-grams (default: 3 for trigrams)
        
    Returns:
        set: Set of n-gram strings
    """
    # Add padding spaces
    text = ' ' + text + ' '
    
    # Generate all n-grams
    return set([text[i:i+n] for i in range(len(text)-n+1)])