import numpy as np
from typing import Optional, Dict, List, Tuple, Any
import json
import os
from datetime import datetime, timedelta
import warnings

# Suppress async warnings for Streamlit caching
warnings.filterwarnings('ignore', category=RuntimeWarning, message='coroutine.*was never awaited')

class CacheEntry:
    def __init__(self, query: str, embedding: List[float], response: str, 
                 model: str, timestamp: datetime):
        self.query = query
        self.embedding = np.array(embedding)
        self.response = response
        self.model = model
        self.timestamp = timestamp

class SemanticCache:
    """
    LLM-based semantic caching using embeddings
    No rule-based logic - pure similarity matching
    """
    
    def __init__(self, similarity_threshold: float = 0.95, max_age_hours: int = 24):
        self.cache: List[CacheEntry] = []
        self.similarity_threshold = similarity_threshold
        self.max_age_hours = max_age_hours
        self.hits = 0
        self.misses = 0
        
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors"""
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
    
    def search(self, query_embedding: List[float]) -> Optional[Tuple[str, str, float]]:
        """
        Search cache for similar query using pure embedding similarity
        Returns: (response, model, similarity) or None
        """
        if not self.cache:
            self.misses += 1
            return None
        
        query_vec = np.array(query_embedding)
        cutoff_time = datetime.now() - timedelta(hours=self.max_age_hours)
        
        best_match = None
        best_similarity = 0.0
        
        for entry in self.cache:
            # Skip expired entries
            if entry.timestamp < cutoff_time:
                continue
            
            similarity = self.cosine_similarity(query_vec, entry.embedding)
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = entry
        
        if best_match and best_similarity >= self.similarity_threshold:
            self.hits += 1
            return (best_match.response, best_match.model, best_similarity)
        
        self.misses += 1
        return None
    
    def add(self, query: str, embedding: List[float], response: str, model: str):
        """Add new entry to cache"""
        entry = CacheEntry(
            query=query,
            embedding=embedding,
            response=response,
            model=model,
            timestamp=datetime.now()
        )
        self.cache.append(entry)
        
        # Limit cache size (keep most recent 1000 entries)
        if len(self.cache) > 1000:
            self.cache = self.cache[-1000:]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache performance statistics"""
        total = self.hits + self.misses
        hit_rate = (self.hits / total * 100) if total > 0 else 0
        
        return {
            "total_queries": total,
            "cache_hits": self.hits,
            "cache_misses": self.misses,
            "hit_rate": f"{hit_rate:.1f}%",
            "cache_size": len(self.cache)
        }
    
    def clear(self):
        """Clear all cache entries"""
        self.cache = []
        self.hits = 0
        self.misses = 0