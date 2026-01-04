"""Builds distributed dense (FAISS) and sparse indexes from the corpus.

Responsibilities:
  - Walk `--corpus` directory, parse .txt/.md/.csv into passages/rows.
  - Chunk text with overlap; build metadata (file, start_line, end_line).
  - Create FAISS shards (e.g., by file hash/mod) and persist to `--out`.
  - Build BM25/TF-IDF index persistently.
  - Persist embedding cache to avoid recomputation.

CLI:
  python -m src.build_index --corpus ./data/corpus --out ./results/index --shards 4
"""

import argparse
import hashlib
import yaml
import os
from pathlib import Path
from typing import List, Dict, Any
from tqdm import tqdm
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from .utils import (
    load_document, chunk_text, walk_files, ensure_dir,
    save_pickle, MetadataStore, Chunk
)


class DocumentLoader:
    """Load and parse corpus files."""
    
    def __init__(self, corpus_dir: Path):
        """Initialize loader.
        
        Args:
            corpus_dir: Root corpus directory
        """
        self.corpus_dir = Path(corpus_dir)
    
    def walk_corpus(self):
        """Walk corpus and yield documents.
        
        Yields:
            Document objects
        """
        extensions = ['.txt', '.md', '.csv']
        files = walk_files(self.corpus_dir, extensions)
        
        for file_path in files:
            try:
                doc = load_document(file_path)
                if doc:
                    yield doc
            except Exception as e:
                print(f"Warning: Failed to load {file_path}: {e}")


class Chunker:
    """Chunk documents with overlap."""
    
    def __init__(self, chunk_size: int = 512, overlap: int = 128, tokenizer_model: str = "google/flan-t5-base"):
        """Initialize chunker.
        
        Args:
            chunk_size: Target chunk size in tokens
            overlap: Overlap size in tokens
            tokenizer_model: Model name for token counting
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.tokenizer_model = tokenizer_model
        self.chunk_id_counter = 0
    
    def chunk_document(self, doc) -> List[Chunk]:
        """Chunk a document.
        
        Args:
            doc: Document object
            
        Returns:
            List of chunks
        """
        chunks = chunk_text(
            text=doc.content,
            chunk_size=self.chunk_size,
            overlap=self.overlap,
            file_path=doc.file_path,
            chunk_id_start=self.chunk_id_counter,
            model_name=self.tokenizer_model
        )
        
        self.chunk_id_counter += len(chunks)
        return chunks


class FAISSShardBuilder:
    """Build distributed FAISS shards."""
    
    def __init__(self, model_name: str, dim: int = 768, num_shards: int = 4):
        """Initialize shard builder.
        
        Args:
            model_name: Sentence transformer model name
            dim: Embedding dimension
            num_shards: Number of shards
        """
        self.model_name = model_name
        self.dim = dim
        self.num_shards = num_shards
        self.model = None
        
        # Initialize shards
        self.shards = {}
        for shard_id in range(num_shards):
            # Use IndexFlatIP for inner product (cosine similarity with normalized vectors)
            self.shards[shard_id] = faiss.IndexFlatIP(dim)
        
        # Track which chunks go to which shards
        self.shard_mappings = {i: [] for i in range(num_shards)}
    
    def load_model(self):
        """Load sentence transformer model on CPU."""
        if self.model is None:
            print(f"Loading embedding model: {self.model_name}")
            # Enforce CPU device to comply with competition rules
            self.model = SentenceTransformer(self.model_name, device='cpu')
            
            # Verify dimension matches
            # Create a dummy embedding to check dimensions
            test_emb = self.model.encode(["test"], convert_to_numpy=True)
            actual_dim = test_emb.shape[1]
            if actual_dim != self.dim:
                print(f"Warning: Model dimension {actual_dim} != expected {self.dim}")
                self.dim = actual_dim
                # Recreate shards with correct dimension
                self.shards = {}
                for shard_id in range(self.num_shards):
                    self.shards[shard_id] = faiss.IndexFlatIP(self.dim)
    
    def get_shard_id(self, file_path: str) -> int:
        """Determine shard ID for a file using hash.
        
        Args:
            file_path: File path
            
        Returns:
            Shard ID
        """
        # Use hash of file path to distribute chunks
        # This ensures all chunks from the same file go to the same shard
        # which can help with diversity/file-based filtering later
        hash_val = int(hashlib.md5(file_path.encode()).hexdigest(), 16)
        return hash_val % self.num_shards
    
    def encode_chunks(self, chunks: List[Chunk]) -> np.ndarray:
        """Encode chunks to embeddings.
        
        Args:
            chunks: List of chunks
            
        Returns:
            Embeddings array (N x dim)
        """
        if self.model is None:
            self.load_model()
        
        texts = [chunk.text for chunk in chunks]
        # normalize_embeddings=True for cosine similarity
        embeddings = self.model.encode(
            texts, 
            show_progress_bar=False, 
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        return embeddings
    
    def add_chunks(self, chunks: List[Chunk]):
        """Add chunks to appropriate shards.
        
        Args:
            chunks: List of chunks
        """
        if not chunks:
            return
        
        # Group chunks by shard
        chunks_by_shard = {}
        for chunk in chunks:
            shard_id = self.get_shard_id(chunk.file_path)
            if shard_id not in chunks_by_shard:
                chunks_by_shard[shard_id] = []
            chunks_by_shard[shard_id].append(chunk)
        
        # Add to each shard
        for shard_id, shard_chunks in chunks_by_shard.items():
            embeddings = self.encode_chunks(shard_chunks)
            self.shards[shard_id].add(embeddings)
            
            # Track mappings (FAISS index -> chunk_id)
            for chunk in shard_chunks:
                self.shard_mappings[shard_id].append(chunk.chunk_id)
    
    def save_shards(self, output_dir: Path):
        """Save all shards to disk.
        
        Args:
            output_dir: Output directory
        """
        ensure_dir(output_dir)
        
        for shard_id, index in self.shards.items():
            shard_path = output_dir / f"shard_{shard_id}.faiss"
            faiss.write_index(index, str(shard_path))
            print(f"Saved shard {shard_id}: {index.ntotal} vectors -> {shard_path}")
            
            # Save shard mappings
            mapping_path = output_dir / f"shard_{shard_id}_mapping.pkl"
            save_pickle(self.shard_mappings[shard_id], mapping_path)


class BM25IndexBuilder:
    """Build BM25 sparse index."""
    
    def __init__(self):
        """Initialize BM25 builder."""
        self.bm25 = None
        self.chunk_ids = []
    
    def build(self, chunks: List[Chunk]):
        """Build BM25 index from chunks.
        
        Args:
            chunks: List of chunks
        """
        # Tokenize chunks (simple whitespace tokenization is fast and sufficient for BM25)
        # For production, we might use a stemmer, but keeping it simple for speed
        tokenized_corpus = [chunk.text.lower().split() for chunk in chunks]
        self.chunk_ids = [chunk.chunk_id for chunk in chunks]
        
        print(f"Building BM25 index for {len(chunks)} chunks...")
        self.bm25 = BM25Okapi(tokenized_corpus)
    
    def save(self, output_path: Path):
        """Save BM25 index and chunk IDs.
        
        Args:
            output_path: Output file path
        """
        data = {
            'bm25': self.bm25,
            'chunk_ids': self.chunk_ids
        }
        save_pickle(data, output_path)
        print(f"Saved BM25 index: {len(self.chunk_ids)} chunks -> {output_path}")


def main():
    """Build indexes from corpus."""
    ap = argparse.ArgumentParser(description="Build FAISS shards and BM25 index")
    ap.add_argument('--corpus', required=True, help='Corpus directory')
    ap.add_argument('--out', required=True, help='Output directory for indexes')
    ap.add_argument('--shards', type=int, default=4, help='Number of FAISS shards')
    ap.add_argument('--model', default='sentence-transformers/all-mpnet-base-v2',
                   help='Sentence transformer model')
    ap.add_argument('--chunk-size', type=int, default=512, help='Chunk size in tokens')
    ap.add_argument('--overlap', type=int, default=128, help='Chunk overlap in tokens')
    args = ap.parse_args()
    
    output_dir = Path(args.out)
    ensure_dir(output_dir)
    
    print("="*60)
    print("BUILDING DISTRIBUTED RAG INDEX")
    print("="*60)
    print(f"Corpus: {args.corpus}")
    print(f"Output: {args.out}")
    print(f"Shards: {args.shards}")
    print(f"Model: {args.model}")
    print(f"Chunk size: {args.chunk_size} tokens")
    print(f"Overlap: {args.overlap} tokens")
    print("="*60)
    
    # Initialize components
    loader = DocumentLoader(args.corpus)
    # Using flan-t5-base for token counting to match generator context
    chunker = Chunker(chunk_size=args.chunk_size, overlap=args.overlap, tokenizer_model="google/flan-t5-base")
    
    # Determine embedding dimension from model
    print("Loading model to determine dimension...")
    temp_model = SentenceTransformer(args.model, device='cpu')
    dim = temp_model.get_sentence_embedding_dimension()
    del temp_model
    
    faiss_builder = FAISSShardBuilder(args.model, dim=dim, num_shards=args.shards)
    bm25_builder = BM25IndexBuilder()
    metadata_store = MetadataStore()
    
    # Process all documents
    print("\nProcessing documents...")
    all_chunks = []
    
    for doc in tqdm(list(loader.walk_corpus()), desc="Loading documents"):
        chunks = chunker.chunk_document(doc)
        all_chunks.extend(chunks)
        
        # Add metadata
        for chunk in chunks:
            metadata_store.add_chunk_obj(chunk)
    
    if not all_chunks:
        print("Error: No chunks generated. Check if corpus directory is empty.")
        return
        
    print(f"\nTotal chunks: {len(all_chunks)}")
    
    # Build FAISS shards
    print("\nBuilding FAISS shards...")
    batch_size = 32
    for i in tqdm(range(0, len(all_chunks), batch_size), desc="Encoding chunks"):
        batch = all_chunks[i:i+batch_size]
        faiss_builder.add_chunks(batch)
    
    faiss_builder.save_shards(output_dir)
    
    # Build BM25 index
    print("\nBuilding BM25 index...")
    bm25_builder.build(all_chunks)
    bm25_builder.save(output_dir / "bm25_index.pkl")
    
    # Save metadata
    print("\nSaving metadata...")
    metadata_store.save(output_dir / "metadata.pkl")
    print(f"Saved metadata: {len(metadata_store)} chunks")
    
    # Save configuration
    config = {
        'model': args.model,
        'dim': dim,
        'num_shards': args.shards,
        'chunk_size': args.chunk_size,
        'overlap': args.overlap,
        'num_chunks': len(all_chunks),
        'num_documents': len(list(Path(args.corpus).rglob('*.*')))
    }
    
    with open(output_dir / "config.yaml", 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"\nSaved configuration: {output_dir / 'config.yaml'}")
    
    print("\n" + "="*60)
    print("INDEX BUILD COMPLETE")
    print("="*60)
    print(f"Total chunks: {len(all_chunks)}")
    print(f"FAISS shards: {args.shards}")
    print(f"Output directory: {output_dir}")
    print("="*60)


if __name__ == "__main__":
    main()