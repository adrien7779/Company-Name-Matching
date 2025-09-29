"""
Data models for storing search results and timing metrics.

This module defines dataclasses used throughout the company matching system
to standardize result formats and performance measurements.
"""

from dataclasses import dataclass
from typing import List


@dataclass
class SearchResult:
    """
    Represents a single company search result.
    
    Attributes:
        company_name (str): The original company name from the dataset
        row_index (int): The row index in the CSV file where this company appears
        score (float): Similarity score (0-100), higher is better
    """
    company_name: str
    row_index: int
    score: float


@dataclass
class TimingMetrics:
    """
    Performance metrics for a search operation.
    
    Attributes:
        method_name (str): Name of the search method used
        search_time_ms (float): Time taken for the search in milliseconds
        results (List[SearchResult]): List of search results returned
    """
    method_name: str
    search_time_ms: float
    results: List[SearchResult]