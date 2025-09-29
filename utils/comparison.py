"""
Utilities for comparing and benchmarking different matching methods.

This module provides functions to run comparisons across multiple matchers
and queries, and to display results in a readable format.
"""

from typing import Dict, List, Optional
from collections import defaultdict

import numpy as np

from models.data_models import SearchResult
from matchers.company_matcher import CompanyMatcher
from matchers.indexed_company_matcher import IndexedCompanyMatcher
from matchers.transformer_company_matcher import TransformerCompanyMatcher


def print_results(query: str, method_name: str, results: List[SearchResult], 
                  time_ms: float, breakdown: Optional[Dict[str, float]] = None) -> None:
    """
    Pretty print search results with timing information.
    
    Args:
        query (str): The search query used
        method_name (str): Name of the matching method
        results (List[SearchResult]): List of search results to display
        time_ms (float): Total search time in milliseconds
        breakdown (Optional[Dict[str, float]]): Optional timing breakdown by stage
    """
    print(f"\n{'='*80}")
    print(f"Method: {method_name}")
    print(f"Query: '{query}'")
    print(f"Time: {time_ms:.3f} ms")
    
    if breakdown:
        print("Breakdown:")
        for key, value in breakdown.items():
            print(f"  {key}: {value:.3f}")
    
    print(f"{'-'*80}")
    print(f"{'Score':<8} {'Row':<8} {'Company Name'}")
    print(f"{'-'*80}")
    
    for result in results:
        print(f"{result.score:6.1f}%  {result.row_index:<8} {result.company_name}")


def compare_methods(matchers: Dict[str, object], queries: List[str], top_n: int = 5) -> None:
    """
    Compare all matching methods across multiple queries.
    
    Runs each matcher on each query and collects timing statistics.
    Displays individual results and summary statistics.
    
    Args:
        matchers (Dict[str, object]): Dictionary mapping method names to matcher instances
        queries (List[str]): List of test queries to run
        top_n (int): Number of top results to return for each query (default: 5)
    """
    print("\n" + "="*80)
    print("PERFORMANCE COMPARISON")
    print("="*80)
    
    all_timings: Dict[str, List[float]] = defaultdict(list)
    
    # Run each query on each matcher
    for query in queries:
        print(f"\n\n{'#'*80}")
        print(f"# Query: '{query}'")
        print(f"{'#'*80}")
        
        for method_name, matcher in matchers.items():
            try:
                # Handle different return signatures
                if isinstance(matcher, IndexedCompanyMatcher):
                    results, time_ms, breakdown = matcher.search(query, top_n)
                    print_results(query, method_name, results, time_ms, breakdown)
                elif isinstance(matcher, TransformerCompanyMatcher):
                    results, time_ms, breakdown = matcher.search(query, top_n)
                    print_results(query, method_name, results, time_ms, breakdown)
                elif isinstance(matcher, CompanyMatcher):
                    results, time_ms = matcher.search(query, top_n)
                    print_results(query, method_name, results, time_ms)
                
                all_timings[method_name].append(time_ms)
                
            except Exception as e:
                print(f"\n{'='*80}")
                print(f"Method: {method_name}")
                print(f"ERROR: {e}")
                import traceback
                traceback.print_exc()
    
    # Print summary statistics
    print("\n\n" + "="*80)
    print("SUMMARY STATISTICS (across all queries)")
    print("="*80)
    print(f"{'Method':<30} {'Avg Time (ms)':<15} {'Min (ms)':<12} {'Max (ms)':<12}")
    print("-"*80)
    
    for method_name, timings in all_timings.items():
        if timings:  # Check if we have any timings
            avg_time = np.mean(timings)
            min_time = np.min(timings)
            max_time = np.max(timings)
            print(f"{method_name:<30} {avg_time:>12.3f}    {min_time:>9.3f}    {max_time:>9.3f}")