"""
N-gram indexed fuzzy matching implementation.

This module provides an optimized fuzzy matching approach that uses character
n-grams to pre-filter candidates before applying fuzzy matching.
"""

import csv
import time
from typing import List, Tuple, Dict
from collections import defaultdict

from rapidfuzz import fuzz, process

from models.data_models import SearchResult
from matchers.base_matcher import BaseMatcher
from utils.text_processing import normalize_text_aggressive, generate_ngrams


class IndexedCompanyMatcher(BaseMatcher):
    """
    N-gram indexed fuzzy matching for faster searches on large datasets.
    
    Uses character trigrams to build an inverted index, allowing rapid
    candidate filtering before applying expensive fuzzy matching.
    
    Two-stage process:
    1. Filter candidates using n-gram overlap
    2. Apply fuzzy matching only to top candidates
    
    Attributes:
        companies (List[Tuple[str, str, int]]): List of (normalized_name, original_name, row_index)
        ngram_index (Dict[str, List[int]]): Inverted index mapping n-grams to company indices
    """
    
    def __init__(self, csv_filepath: str):
        """
        Initialize matcher, load companies, and build n-gram index.
        
        Args:
            csv_filepath (str): Path to CSV file with company names in first column
        """
        self.companies: List[Tuple[str, str, int]] = []
        self.ngram_index: Dict[str, List[int]] = {}
        self.load_and_index(csv_filepath)
    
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
        Load companies from CSV (implemented in load_and_index).
        
        Args:
            csv_filepath (str): Path to the CSV file
        """
        # This method is implemented as part of load_and_index
        pass
    
    def load_and_index(self, csv_filepath: str) -> None:
        """
        Load company names and build n-gram index.
        
        Reads CSV file and creates an inverted index mapping each
        character trigram to the list of companies containing it.
        
        Args:
            csv_filepath (str): Path to the CSV file
        """
        print("\nLoading and indexing companies (IndexedCompanyMatcher)...")
        start = time.time()
        
        with open(csv_filepath, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader)  # Skip header row
            
            for idx, row in enumerate(reader):
                if row:
                    original_name = row[0]
                    normalized_name = self.normalize_text(original_name)
                    self.companies.append((normalized_name, original_name, idx))
                    
                    # Build n-gram index
                    ngrams = generate_ngrams(normalized_name)
                    for ngram in ngrams:
                        if ngram not in self.ngram_index:
                            self.ngram_index[ngram] = []
                        self.ngram_index[ngram].append(idx)
        
        index_time = time.time() - start
        print(f"  Loaded and indexed {len(self.companies)} companies in {index_time:.2f}s")
        print(f"  N-gram index size: {len(self.ngram_index)} unique trigrams")
    
    def get_candidates(self, query: str, max_candidates: int = 500) -> List[int]:
        """
        Get candidate company indices using n-gram overlap.
        
        Ranks companies by number of shared n-grams with the query,
        returning the top candidates for fuzzy matching.
        
        Args:
            query (str): Normalized query string
            max_candidates (int): Maximum number of candidates to return (default: 500)
            
        Returns:
            List[int]: Indices of candidate companies, ordered by n-gram overlap
        """
        query_ngrams = generate_ngrams(self.normalize_text(query))
        candidate_scores: Dict[int, int] = {}
        
        # Count n-gram overlaps
        for ngram in query_ngrams:
            if ngram in self.ngram_index:
                for company_idx in self.ngram_index[ngram]:
                    candidate_scores[company_idx] = candidate_scores.get(company_idx, 0) + 1
        
        # Sort by overlap count and take top candidates
        sorted_candidates = sorted(
            candidate_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        return [idx for idx, _ in sorted_candidates[:max_candidates]]
    
    def search(self, query: str, top_n: int = 5) -> Tuple[List[SearchResult], float, Dict[str, float]]:
        """
        Search for companies using two-stage indexed approach.
        
        Stage 1: Filter candidates using n-gram overlap
        Stage 2: Apply fuzzy matching to filtered candidates
        
        Args:
            query (str): Company name to search for
            top_n (int): Number of top matches to return (default: 5)
            
        Returns:
            Tuple containing:
                - List[SearchResult]: Top matching companies
                - float: Total search time in milliseconds
                - Dict[str, float]: Timing breakdown for each stage
        """
        normalized_query = self.normalize_text(query)
        
        start = time.perf_counter()
        
        # Stage 1: N-gram filtering
        filter_start = time.perf_counter()
        candidate_indices = self.get_candidates(query, max_candidates=500)
        filter_time = (time.perf_counter() - filter_start) * 1000
        
        # Stage 2: Fuzzy matching on candidates
        fuzzy_start = time.perf_counter()
        candidates = [self.companies[i] for i in candidate_indices]
        
        if not candidates:
            # Fallback if no candidates found
            candidates = self.companies[:1000]
        
        results = process.extract(
            normalized_query,
            [c[0] for c in candidates],
            scorer=fuzz.token_sort_ratio,
            limit=top_n
        )
        fuzzy_time = (time.perf_counter() - fuzzy_start) * 1000
        
        total_time = (time.perf_counter() - start) * 1000
        
        # Convert to SearchResult objects
        matches: List[SearchResult] = []
        for match_text, score, match_idx in results:
            original_name = candidates[match_idx][1]
            row_index = candidates[match_idx][2]
            matches.append(SearchResult(original_name, row_index, float(score)))
        
        # Timing breakdown for analysis
        timing_breakdown: Dict[str, float] = {
            'filter_time_ms': filter_time,
            'fuzzy_time_ms': fuzzy_time,
            'num_candidates': float(len(candidate_indices)),
            'total_time_ms': total_time
        }
        
        return matches, total_time, timing_breakdown