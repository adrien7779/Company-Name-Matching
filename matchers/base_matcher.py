"""
Base interface for company matcher implementations.

This module defines the common interface that all matcher classes should follow.
"""

from abc import ABC, abstractmethod
from typing import List, Tuple
from models.data_models import SearchResult


class BaseMatcher(ABC):
    """
    Abstract base class for company name matchers.
    
    All matcher implementations should inherit from this class
    and implement the required methods.
    """
    
    @abstractmethod
    def load_companies(self, csv_filepath: str) -> None:
        """
        Load company data from CSV file.
        
        Args:
            csv_filepath (str): Path to the CSV file containing company data
        """
        pass
    
    @abstractmethod
    def search(self, query: str, top_n: int = 5) -> Tuple:
        """
        Search for companies matching the query.
        
        Args:
            query (str): Company name to search for
            top_n (int): Number of top results to return
            
        Returns:
            Tuple: Implementation-specific return format, but must include
                   (List[SearchResult], float) at minimum
        """
        pass
    
    @abstractmethod
    def normalize_text(self, text: str) -> str:
        """
        Normalize text according to matcher's strategy.
        
        Args:
            text (str): Raw text to normalize
            
        Returns:
            str: Normalized text
        """
        pass