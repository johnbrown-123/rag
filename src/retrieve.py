"""Hybrid retrieval: fan-out query to dense shards + sparse index, then fuse.

Expected functions:
  - encode_query(text) -> vector
  - retrieve_dense(vec, topk) across shards -> list[Passage]
  - retrieve_sparse(query, topk) -> list[Passage]
  - fuse_and_dedupe(dense, sparse) -> list[Passage]

Each Passage should include provenance: file, line range, score.
"""

import yaml
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from .utils import load_pickle, MetadataStore


@dataclass
class Passage:
    """Data class for retrieved passages with metadata."""
    chunk_id: int
    text: str
    score: float
    file: str
    start_char: int = 0
    end_char: int = 0
    start_line: int = 0
    end_line: int = 0
    retrieval_method: str = ""  # 'dense', 'sparse', or 'hybrid'
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'Passage':
        """Create from dictionary."""
        return cls(**data)


class DenseRetriever:
    """Query FAISS shards in parallel."""
    
    def __init__(self, index_dir: Path, model_name: str):
        """Initialize dense retriever.
        
        Args:
            index_dir: Directory containing FAISS shards
            model_name: Sentence transformer model name
        """
        self.index_dir = Path(index_dir)
        self.model_name = model_name
        self.model = None
        self.shards = []
        self.shard_mappings = []
        self.metadata_store = None
        
        self.load_shards()
    
    def load_model(self):
        """Load sentence transformer model on CPU."""
        if self.model is None:
            # Enforce CPU usage
            self.model = SentenceTransformer(self.model_name, device='cpu')
    
    def load_shards(self):
        """Load all FAISS shards and mappings."""
        shard_files = sorted(self.index_dir.glob("shard_*.faiss"))
        
        if not shard_files:
            print(f"Warning: No FAISS shards found in {self.index_dir}")
            return

        print(f"Loading {len(shard_files)} FAISS shards...")
        for shard_file in shard_files:
            try:
                shard_id = int(shard_file.stem.split('_')[1])
                index = faiss.read_index(str(shard_file))
                self.shards.append((shard_id, index))
                
                # Load mapping
                mapping_file = self.index_dir / f"shard_{shard_id}_mapping.pkl"
                if mapping_file.exists():
                    mapping = load_pickle(mapping_file)
                    self.shard_mappings.append(mapping)
                else:
                    self.shard_mappings.append([])
            except Exception as e:
                print(f"Error loading shard {shard_file}: {e}")
        
        # Load metadata
        metadata_file = self.index_dir / "metadata.pkl"
        if metadata_file.exists():
            self.metadata_store = MetadataStore()
            self.metadata_store.load(metadata_file)
    
    def encode_query(self, query: str) -> np.ndarray:
        """Encode query to embedding vector.
        
        Args:
            query: Query text
            
        Returns:
            Embedding vector
        """
        if self.model is None:
            self.load_model()
        
        # normalize_embeddings=True for cosine similarity
        embedding = self.model.encode(
            [query], 
            convert_to_numpy=True, 
            normalize_embeddings=True
        )
        return embedding[0]
    
    def search_shard(self, shard_id: int, query_vec: np.ndarray, top_k: int) -> List[Tuple[int, float]]:
        """Search a single shard.
        
        Args:
            shard_id: Shard ID
            query_vec: Query embedding
            top_k: Number of results
            
        Returns:
            List of (chunk_id, score) tuples
        """
        for sid, index in self.shards:
            if sid == shard_id:
                # Search
                scores, indices = index.search(query_vec.reshape(1, -1), top_k)
                
                # Map FAISS indices to chunk IDs
                results = []
                for idx, score in zip(indices[0], scores[0]):
                    if idx != -1 and sid < len(self.shard_mappings) and idx < len(self.shard_mappings[sid]):
                        chunk_id = self.shard_mappings[sid][idx]
                        results.append((chunk_id, float(score)))
                
                return results
        
        return []
    
    def search_all_shards(self, query_vec: np.ndarray, top_k_per_shard: int = 20) -> List[Tuple[int, float]]:
        """Search all shards in parallel and aggregate results.
        
        Args:
            query_vec: Query embedding
            top_k_per_shard: Number of results per shard
            
        Returns:
            Aggregated list of (chunk_id, score) tuples
        """
        all_results = []
        
        # Search shards in parallel using thread pool for speed
        with ThreadPoolExecutor(max_workers=max(1, len(self.shards))) as executor:
            futures = []
            for shard_id, _ in self.shards:
                future = executor.submit(self.search_shard, shard_id, query_vec, top_k_per_shard)
                futures.append(future)
            
            for future in futures:
                try:
                    results = future.result()
                    all_results.extend(results)
                except Exception as e:
                    print(f"Error searching shard: {e}")
        
        # Sort by score and deduplicate
        all_results.sort(key=lambda x: x[1], reverse=True)
        
        return all_results
    
    def retrieve(self, query: str, top_k: int = 50) -> List[Passage]:
        """Retrieve passages for query.
        
        Args:
            query: Query text
            top_k: Number of results
            
        Returns:
            List of Passage objects
        """
        if not self.shards:
            return []

        # Encode query
        query_vec = self.encode_query(query)
        
        # Search all shards
        # We fetch more results initially to allow for re-ranking fusion later
        results = self.search_all_shards(query_vec, top_k_per_shard=max(20, top_k // len(self.shards)))
        
        # Convert to Passage objects
        passages = []
        for chunk_id, score in results[:top_k]:
            metadata = self.metadata_store.get_chunk(chunk_id) if self.metadata_store else {}
            
            passage = Passage(
                chunk_id=chunk_id,
                text=metadata.get('text', ''),
                score=score,
                file=metadata.get('file_path', ''),
                start_char=metadata.get('start_char', 0),
                end_char=metadata.get('end_char', 0),
                start_line=metadata.get('start_line', 0),
                end_line=metadata.get('end_line', 0),
                retrieval_method='dense'
            )
            passages.append(passage)
        
        return passages


class SparseRetriever:
    """Query BM25 index."""
    
    def __init__(self, index_path: Path):
        """Initialize sparse retriever.
        
        Args:
            index_path: Path to BM25 index pickle
        """
        self.index_path = Path(index_path)
        self.bm25 = None
        self.chunk_ids = []
        self.metadata_store = None
        
        self.load_index()
    
    def load_index(self):
        """Load BM25 index."""
        if not self.index_path.exists():
            print(f"Warning: BM25 index not found at {self.index_path}")
            return

        print(f"Loading BM25 index from {self.index_path}...")
        try:
            data = load_pickle(self.index_path)
            self.bm25 = data['bm25']
            self.chunk_ids = data['chunk_ids']
            
            # Load metadata
            metadata_file = self.index_path.parent / "metadata.pkl"
            if metadata_file.exists():
                self.metadata_store = MetadataStore()
                self.metadata_store.load(metadata_file)
        except Exception as e:
            print(f"Error loading BM25 index: {e}")
    
    def search(self, query: str, top_k: int = 50) -> List[Tuple[int, float]]:
        """Search BM25 index.
        
        Args:
            query: Query text
            top_k: Number of results
            
        Returns:
            List of (chunk_id, score) tuples
        """
        if self.bm25 is None:
            return []

        # Tokenize query
        tokenized_query = query.lower().split()
        
        # Get BM25 scores
        scores = self.bm25.get_scores(tokenized_query)
        
        # Sort and get top-k
        # We use partition for O(N) instead of O(N log N) full sort if possible, 
        # but argsort is cleaner for getting indices
        if len(scores) > top_k:
            top_indices = np.argpartition(scores, -top_k)[-top_k:]
            # sort the top k
            top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
        else:
            top_indices = np.argsort(scores)[::-1]
        
        results = []
        for idx in top_indices:
            if idx < len(self.chunk_ids):
                chunk_id = self.chunk_ids[idx]
                score = float(scores[idx])
                # Filter out zero scores (no keyword match)
                if score > 0:
                    results.append((chunk_id, score))
        
        return results
    
    def retrieve(self, query: str, top_k: int = 50) -> List[Passage]:
        """Retrieve passages for query.
        
        Args:
            query: Query text
            top_k: Number of results
            
        Returns:
            List of Passage objects
        """
        results = self.search(query, top_k)
        
        # Convert to Passage objects
        passages = []
        for chunk_id, score in results:
            metadata = self.metadata_store.get_chunk(chunk_id) if self.metadata_store else {}
            
            passage = Passage(
                chunk_id=chunk_id,
                text=metadata.get('text', ''),
                score=score,
                file=metadata.get('file_path', ''),
                start_char=metadata.get('start_char', 0),
                end_char=metadata.get('end_char', 0),
                start_line=metadata.get('start_line', 0),
                end_line=metadata.get('end_line', 0),
                retrieval_method='sparse'
            )
            passages.append(passage)
        
        return passages


class HybridRetriever:
    """Fuse dense + sparse results using Reciprocal Rank Fusion."""
    
    def __init__(
        self,
        index_dir: Path,
        model_name: Optional[str] = None,
        alpha: float = 0.5,
        use_rrf: bool = True
    ):
        """Initialize hybrid retriever.
        
        Args:
            index_dir: Directory containing indexes
            model_name: Sentence transformer model (loads from config if None)
            alpha: Weight for dense retrieval (1-alpha for sparse)
            use_rrf: Use Reciprocal Rank Fusion instead of score fusion
        """
        self.index_dir = Path(index_dir)
        self.alpha = alpha
        self.use_rrf = use_rrf
        
        # Load config
        config_file = self.index_dir / "config.yaml"
        if config_file.exists():
            with open(config_file) as f:
                config = yaml.safe_load(f)
            if model_name is None:
                model_name = config.get('model', 'sentence-transformers/all-mpnet-base-v2')
        else:
            if model_name is None:
                model_name = 'sentence-transformers/all-mpnet-base-v2'
        
        # Initialize retrievers
        self.dense_retriever = DenseRetriever(index_dir, model_name)
        bm25_path = index_dir / "bm25_index.pkl"
        self.sparse_retriever = SparseRetriever(bm25_path)
    
    def retrieve(self, query: str, top_k: int = 50, dense_k: int = 100, sparse_k: int = 100) -> List[Passage]:
        """Retrieve passages using hybrid fusion.
        
        Args:
            query: Query text
            top_k: Number of final results
            dense_k: Number of results from dense retrieval
            sparse_k: Number of results from sparse retrieval
            
        Returns:
            List of fused and deduplicated Passage objects
        """
        # Retrieve from both methods
        dense_passages = self.dense_retriever.retrieve(query, dense_k)
        sparse_passages = self.sparse_retriever.retrieve(query, sparse_k)
        
        if self.use_rrf:
            # Reciprocal Rank Fusion
            fused = self.reciprocal_rank_fusion(dense_passages, sparse_passages, k=60)
        else:
            # Score-based fusion
            fused = self.fuse_scores(dense_passages, sparse_passages)
        
        return fused[:top_k]
    
    def reciprocal_rank_fusion(
        self,
        dense_passages: List[Passage],
        sparse_passages: List[Passage],
        k: int = 60
    ) -> List[Passage]:
        """Reciprocal Rank Fusion algorithm.
        
        Args:
            dense_passages: Results from dense retrieval
            sparse_passages: Results from sparse retrieval
            k: RRF constant (typically 60)
            
        Returns:
            Fused and ranked passages
        """
        # Create passage dictionary
        passage_dict = {}
        
        # Add dense results with RRF scores
        for rank, passage in enumerate(dense_passages):
            # score = 1 / (k + rank)
            rrf_score = 1.0 / (k + rank + 1)
            if passage.chunk_id not in passage_dict:
                passage_dict[passage.chunk_id] = {
                    'passage': passage,
                    'score': 0.0,
                    'dense_rank': rank,
                    'sparse_rank': None
                }
            passage_dict[passage.chunk_id]['score'] += self.alpha * rrf_score
        
        # Add sparse results with RRF scores
        for rank, passage in enumerate(sparse_passages):
            rrf_score = 1.0 / (k + rank + 1)
            if passage.chunk_id not in passage_dict:
                passage_dict[passage.chunk_id] = {
                    'passage': passage,
                    'score': 0.0,
                    'dense_rank': None,
                    'sparse_rank': rank
                }
            else:
                # Update passage text if it was empty (shouldn't happen with correct metadata)
                if not passage_dict[passage.chunk_id]['passage'].text:
                    passage_dict[passage.chunk_id]['passage'] = passage
            
            passage_dict[passage.chunk_id]['score'] += (1 - self.alpha) * rrf_score
            passage_dict[passage.chunk_id]['sparse_rank'] = rank
        
        # Sort by fused score
        fused = sorted(passage_dict.values(), key=lambda x: x['score'], reverse=True)
        
        # Return passages with updated scores
        result = []
        for item in fused:
            passage = item['passage']
            passage.score = item['score']
            passage.retrieval_method = 'hybrid'
            result.append(passage)
        
        return result
    
    def fuse_scores(
        self,
        dense_passages: List[Passage],
        sparse_passages: List[Passage]
    ) -> List[Passage]:
        """Fuse passages using normalized score combination.
        
        Args:
            dense_passages: Results from dense retrieval
            sparse_passages: Results from sparse retrieval
            
        Returns:
            Fused passages
        """
        # Normalize dense scores
        if dense_passages:
            dense_scores = [p.score for p in dense_passages]
            min_d, max_d = min(dense_scores), max(dense_scores)
            if max_d > min_d:
                for p in dense_passages:
                    p.score = (p.score - min_d) / (max_d - min_d)
        
        # Normalize sparse scores
        if sparse_passages:
            sparse_scores = [p.score for p in sparse_passages]
            min_s, max_s = min(sparse_scores), max(sparse_scores)
            if max_s > min_s:
                for p in sparse_passages:
                    p.score = (p.score - min_s) / (max_s - min_s)
        
        # Combine
        passage_dict = {}
        
        for passage in dense_passages:
            passage_dict[passage.chunk_id] = passage
            passage.score *= self.alpha
        
        for passage in sparse_passages:
            if passage.chunk_id in passage_dict:
                passage_dict[passage.chunk_id].score += (1 - self.alpha) * passage.score
            else:
                passage.score *= (1 - self.alpha)
                passage_dict[passage.chunk_id] = passage
        
        # Sort and mark as hybrid
        fused = sorted(passage_dict.values(), key=lambda x: x.score, reverse=True)
        for p in fused:
            p.retrieval_method = 'hybrid'
        
        return fused