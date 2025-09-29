"""
Basic fuzzy matching implementation using RapidFuzz.

This module provides a straightforward fuzzy matching approach that compares
the query against all companies in the dataset.
"""

import csv
import time
from typing import List, Tuple

from rapidfuzz import fuzz, process

from models.data_models import SearchResult
from matchers.base_matcher import BaseMatcher
from utils.text_processing import normalize_text_aggressive


class CompanyMatcher(BaseMatcher):
    """
    Basic fuzzy matching approach using RapidFuzz library.
    
    This matcher normalizes company names and performs direct fuzzy matching
    against all entries. Best for smaller datasets or when maximum accuracy
    is needed.
    
    Attributes:
        companies (List[Tuple[str, str, int]]): List of (normalized_name, original_name, row_index)
    """
    
    def __init__(self, csv_filepath: str):
        """
        Initialize matcher and load company data.
        
        Args:
            csv_filepath (str): Path to CSV file with company names in first column
        """
        self.companies: List[Tuple[str, str, int]] = []
        self.load_companies(csv_filepath)
    
    def normalize_text(self, text: str) -> str:
        """
        Normalize text using aggressive normalization strategy.
        
        Args:
            text (str): Raw company name
            
        Returns:
            str: Normalized company name
        """
        return normalize_text_aggressive(text)
    
    def load_companies(self, csv_filepath: str) -> None:
        """
        Load company names from CSV file.
        
        Expects company names in the first column, with a header row.
        
        Args:
            csv_filepath (str): Path to the CSV file
        """
        print("Loading companies (CompanyMatcher)...")
        start = time.time()
        
        with open(csv_filepath, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader)  # Skip header row
            
            for idx, row in enumerate(reader):
                if row:
                    original_name = row[0]
                    normalized_name = self.normalize_text(original_name)
                    self.companies.append((normalized_name, original_name, idx))
        
        print(f"  Loaded {len(self.companies)} companies in {time.time()-start:.2f}s")
    
    def search(self, query: str, top_n: int = 5) -> Tuple[List[SearchResult], float]:
        """
        Search for companies matching the query using fuzzy matching.
        
        Args:
            query (str): Company name to search for
            top_n (int): Number of top matches to return (default: 5)
            
        Returns:
            Tuple[List[SearchResult], float]: 
                - List of search results ordered by score (highest first)
                - Search time in milliseconds
        """
        normalized_query = self.normalize_text(query)
        
        start = time.perf_counter()
        
        # Use RapidFuzz to find best matches
        results = process.extract(
            normalized_query,
            [comp[0] for comp in self.companies],
            scorer=fuzz.token_sort_ratio,
            limit=top_n
        )
        
        search_time = (time.perf_counter() - start) * 1000  # Convert to ms
        
        # Convert to SearchResult objects
        matches: List[SearchResult] = []
        for match_text, score, match_idx in results:
            original_name = self.companies[match_idx][1]
            row_index = self.companies[match_idx][2]
            matches.append(SearchResult(original_name, row_index, float(score)))
        
        return matches, search_time