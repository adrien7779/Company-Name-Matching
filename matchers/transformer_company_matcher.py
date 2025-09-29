"""
Transformer-based semantic matching using sentence embeddings and FAISS.
"""

import csv
import time
import os
from typing import List, Tuple, Dict

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
import faiss

from models.data_models import SearchResult
from matchers.base_matcher import BaseMatcher
from utils.text_processing import normalize_text_light


class TransformerCompanyMatcher(BaseMatcher):
   """
   Semantic similarity matching using sentence transformers and FAISS HNSW.
   Caches encodings as CSV for faster subsequent loads.
   """
   
   def __init__(self, csv_filepath: str, model_name: str = 'all-MiniLM-L6-v2'):
       """Initialize matcher with persistent encoding cache."""
       self.csv_filepath = csv_filepath
       self.model_name = model_name
       self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
       self.encoding_path = csv_filepath.replace('.csv', '_encodings.csv')
       
       self.companies: List[Tuple[str, str, int]] = []
       self.company_vectors = None
       self.faiss_index = None
       self.model = None
       
       print(f"Using device: {self.device}")
       self.load_and_encode(csv_filepath)
   
   def normalize_text(self, text: str) -> str:
       """Normalize text using light normalization."""
       return normalize_text_light(text)
   
   def load_companies(self, csv_filepath: str) -> None:
       """Load companies from CSV."""
       pass  # Implemented in load_and_encode
   
   def load_and_encode(self, csv_filepath: str) -> None:
       """Load companies and encodings (from cache or generate new)."""
       print(f"\nInitializing TransformerCompanyMatcher ({self.model_name})...")
       start_time = time.time()
       
       # Load companies
       with open(csv_filepath, 'r', encoding='utf-8') as f:
           reader = csv.reader(f)
           next(reader)  # Skip header
           for idx, row in enumerate(reader):
               if row:
                   original_name = row[0]
                   normalized_name = self.normalize_text(original_name)
                   self.companies.append((normalized_name, original_name, idx))
       
       print(f"  Loaded {len(self.companies)} companies")
       
       # Load model
       self.model = SentenceTransformer(self.model_name, device=self.device)
       
       # Try loading cached encodings
       if os.path.exists(self.encoding_path):
           print(f"  Loading cached encodings from {self.encoding_path}...")
           self.company_vectors = np.loadtxt(self.encoding_path, delimiter=',', dtype=np.float32)
           print(f"  Loaded cached vectors: shape {self.company_vectors.shape}")
       else:
           print(f"  Encoding companies (this may take a while)...")
           company_texts = [comp[0] for comp in self.companies]
           self.company_vectors = self.model.encode(
               company_texts,
               show_progress_bar=True,
               batch_size=32,
               convert_to_numpy=True
           ).astype(np.float32)
           
           # Save encodings
           print(f"  Saving encodings to {self.encoding_path}...")
           np.savetxt(self.encoding_path, self.company_vectors, delimiter=',', fmt='%.8f')
           print(f"  Encodings saved")
       
       # Build FAISS index
       self._build_faiss_index()
       
       print(f"  Initialization complete in {time.time() - start_time:.2f}s")
   
   def _build_faiss_index(self) -> None:
       """Build FAISS HNSW index for cosine similarity."""
       print("  Building FAISS HNSW index...")
       
       # Normalize vectors for cosine similarity
       faiss.normalize_L2(self.company_vectors)
       
       # Create HNSW index (use IndexFlatIP for small datasets)
       dimension = self.company_vectors.shape[1]
       num_vectors = self.company_vectors.shape[0]
       
       if num_vectors < 10000:
           self.faiss_index = faiss.IndexFlatIP(dimension)
       else:
           self.faiss_index = faiss.IndexHNSWFlat(dimension, 32)
           self.faiss_index.hnsw.efConstruction = 200
           self.faiss_index.hnsw.efSearch = 64
       
       self.faiss_index.add(self.company_vectors)
       print(f"  Index built with {self.faiss_index.ntotal} vectors")
   
   def search(self, query: str, top_n: int = 5) -> Tuple[List[SearchResult], float, Dict[str, float]]:
       """
       Search for similar companies using cosine similarity.
       
       Returns:
           Tuple of (matches, total_time_ms, timing_breakdown)
       """
       normalized_query = self.normalize_text(query)
       start = time.perf_counter()
       
       # Encode query
       encode_start = time.perf_counter()
       query_vector = self.model.encode(
           [normalized_query],
           convert_to_numpy=True,
           show_progress_bar=False
       ).astype(np.float32)
       faiss.normalize_L2(query_vector)
       encode_time = (time.perf_counter() - encode_start) * 1000
       
       # Search with FAISS
       search_start = time.perf_counter()
       distances, indices = self.faiss_index.search(query_vector, top_n)
       search_time = (time.perf_counter() - search_start) * 1000
       
       total_time = (time.perf_counter() - start) * 1000
       
       # Build results
       matches = []
       for idx, distance in zip(indices[0], distances[0]):
           original_name = self.companies[int(idx)][1]
           row_index = self.companies[int(idx)][2]
           score = float(distance) * 100  # Cosine similarity as percentage
           matches.append(SearchResult(original_name, row_index, score))
       
       timing_breakdown = {
           'encode_time_ms': encode_time,
           'search_time_ms': search_time,
           'total_time_ms': total_time
       }
       
       return matches, total_time, timing_breakdown