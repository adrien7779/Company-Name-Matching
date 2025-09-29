"""
Main script for comparing company name matching methods.

This script demonstrates and benchmarks three different approaches:
1. Basic RapidFuzz fuzzy matching
2. N-gram indexed fuzzy matching
3. Transformer-based semantic matching (optional)

Usage:
    python main.py
    
Make sure to update csv_file variable with your data file path.
"""

from typing import Dict
# set the path to current directory for imports

from matchers.company_matcher import CompanyMatcher
from matchers.indexed_company_matcher import IndexedCompanyMatcher
from matchers.transformer_company_matcher import TransformerCompanyMatcher

from utils.comparison import compare_methods


from utils.comparison import compare_methods


def main():
    """
    Main function to initialize matchers and run comparison benchmarks.
    """
    # Configuration
    csv_file = "data.csv"  # Replace with your file path
    
    # Test queries with various challenges
    test_queries = [
        "big impact graphics",        # Exact match (without suffix)
        "big impakt grafics",         # Multiple typos
        "! ltd",                      # Very short, special characters
        "impact graphics",            # Partial match
        "graphics big impact",        # Wrong word order
        "biiig impact graphhics",     # Character repetition typos
    ]
    
    print("="*80)
    print("COMPANY NAME FUZZY MATCHING - PERFORMANCE COMPARISON")
    print("="*80)
    
    # Initialize all matchers
    matchers: Dict[str, object] = {}
    
    # 1. Basic fuzzy matcher
    print("\n[1/3] Initializing CompanyMatcher (Basic RapidFuzz)...")
    matchers['1. Basic RapidFuzz'] = CompanyMatcher(csv_file)
    
    # 2. Indexed matcher
    print("\n[2/3] Initializing IndexedCompanyMatcher (N-gram + RapidFuzz)...")
    matchers['2. N-gram + RapidFuzz'] = IndexedCompanyMatcher(csv_file)
    
    # 3. Transformer matcher (optional)
    print("\n[3/3] Initializing TransformerCompanyMatcher (FAISS + Sentence Transformers)...")
    try:
        matchers['3. Transformer + FAISS'] = TransformerCompanyMatcher(csv_file)
    except Exception as e:
        print(f"  Skipping transformer matcher: {e}")
        import traceback
        traceback.print_exc()
    
    # Run comparison
    print("\n\n" + "="*80)
    print("Starting search comparison...")
    print("="*80)
    
    compare_methods(matchers, test_queries, top_n=5)
    
    print("\n\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()