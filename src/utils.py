"""Shared utilities for the RAG system.

This module provides common functionality used across all components:
- Text chunking with overlap
- Document loading (.txt, .md, .csv)
- Token counting using model-specific tokenizers
- Performance optimization (Quantization)
- Metadata storage
"""

import os
import json
import pickle
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict
import torch
from transformers import AutoTokenizer

@dataclass
class Chunk:
    """Represents a text chunk with metadata."""
    chunk_id: int
    text: str
    file_path: str
    start_char: int
    end_char: int
    start_line: int = 0
    end_line: int = 0
    token_count: int = 0
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'Chunk':
        """Create from dictionary."""
        return cls(**data)

@dataclass
class Document:
    """Represents a loaded document."""
    file_path: str
    content: str
    file_type: str  # 'txt', 'md', 'csv'
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)

# Global cache for tokenizers to save memory/time
TOKENIZER_CACHE = {}

def get_tokenizer(model_name: str):
    """Get or load a tokenizer from cache."""
    if model_name not in TOKENIZER_CACHE:
        try:
            TOKENIZER_CACHE[model_name] = AutoTokenizer.from_pretrained(model_name)
        except Exception:
            # Fallback to a standard tokenizer if specific one fails
            TOKENIZER_CACHE[model_name] = AutoTokenizer.from_pretrained("gpt2")
    return TOKENIZER_CACHE[model_name]

def count_tokens(text: str, model_name: str = "google/flan-t5-base") -> int:
    """Count tokens in text using the specific model's tokenizer.
    
    Args:
        text: Text to count tokens for
        model_name: Model name for tokenizer
        
    Returns:
        Number of tokens
    """
    if not text:
        return 0
    tokenizer = get_tokenizer(model_name)
    return len(tokenizer.encode(text))

def quantize_model_for_cpu(model: torch.nn.Module) -> torch.nn.Module:
    """Apply dynamic quantization to a model for CPU inference.
    
    This reduces model size and improves latency on CPU-only environments.
    """
    try:
        # Quantize Linear and LSTM layers which are common in Transformers
        quantized_model = torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
        return quantized_model
    except Exception as e:
        print(f"Quantization failed, using original model: {e}")
        return model

def calculate_cost(tokens: int, model: str, operation: str = "completion") -> float:
    """Calculate API cost (Local models return 0.0)."""
    # Manual specifies no external APIs, so local inference cost is 0
    return 0.0

def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 128,
    file_path: str = "",
    chunk_id_start: int = 0,
    model_name: str = "google/flan-t5-base"
) -> List[Chunk]:
    """Chunk text with overlap and metadata."""
    if not text.strip():
        return []
    
    # Improved splitting: split by double newlines or sentences to preserve context
    paragraphs = text.split('\n\n')
    
    chunks = []
    current_chunk_text = ""
    current_tokens = 0
    chunk_id = chunk_id_start
    start_char = 0
    
    tokenizer = get_tokenizer(model_name)
    
    for para in paragraphs:
        para_tokens = len(tokenizer.encode(para))
        
        if current_tokens + para_tokens > chunk_size and current_chunk_text:
            # Save current chunk
            end_char = start_char + len(current_chunk_text)
            chunks.append(Chunk(
                chunk_id=chunk_id,
                text=current_chunk_text.strip(),
                file_path=file_path,
                start_char=start_char,
                end_char=end_char,
                token_count=current_tokens
            ))
            chunk_id += 1
            
            # Start new chunk with overlap logic (simplified for paragraph level)
            words = current_chunk_text.split()
            overlap_text = " ".join(words[-int(len(words)*0.2):]) # 20% word overlap
            current_chunk_text = overlap_text + " " + para
            current_tokens = len(tokenizer.encode(current_chunk_text))
            start_char = end_char - len(overlap_text)
        else:
            if current_chunk_text:
                current_chunk_text += "\n\n" + para
            else:
                current_chunk_text = para
            current_tokens += para_tokens
            
    # Add final chunk
    if current_chunk_text:
        chunks.append(Chunk(
            chunk_id=chunk_id,
            text=current_chunk_text.strip(),
            file_path=file_path,
            start_char=start_char,
            end_char=start_char + len(current_chunk_text),
            token_count=current_tokens
        ))
    
    return chunks

def load_document(file_path: Path) -> Optional[Document]:
    """Load document from file."""
    file_path = Path(file_path)
    if not file_path.exists():
        return None
    
    file_type = file_path.suffix.lower().lstrip('.')
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        
        metadata = {
            'file_name': file_path.name,
            'file_size': file_path.stat().st_size,
        }
        
        return Document(
            file_path=str(file_path),
            content=content,
            file_type=file_type if file_type in ['txt', 'md', 'csv'] else 'txt',
            metadata=metadata
        )
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None

def save_json(data: Any, file_path: Path, indent: int = 2) -> None:
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)

def load_json(file_path: Path) -> Any:
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_jsonl(data: List[Dict], file_path: Path) -> None:
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

def save_pickle(data: Any, file_path: Path) -> None:
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)

def load_pickle(file_path: Path) -> Any:
    with open(file_path, 'rb') as f:
        return pickle.load(f)

class MetadataStore:
    """Store and query chunk metadata."""
    def __init__(self):
        self.metadata: Dict[int, Dict[str, Any]] = {}
    def add_chunk_obj(self, chunk: Chunk) -> None:
        self.metadata[chunk.chunk_id] = chunk.to_dict()
    def get_chunk(self, chunk_id: int) -> Optional[Dict[str, Any]]:
        return self.metadata.get(chunk_id)
    def save(self, file_path: Path) -> None:
        save_pickle(self.metadata, file_path)
    def load(self, file_path: Path) -> None:
        self.metadata = load_pickle(file_path)
    def __len__(self) -> int:
        return len(self.metadata)

def ensure_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path

def walk_files(directory: Path, extensions: List[str] = None) -> List[Path]:
    directory = Path(directory)
    files = []
    for root, _, filenames in os.walk(directory):
        for filename in filenames:
            file_path = Path(root) / filename
            if extensions is None or file_path.suffix.lower() in extensions:
                files.append(file_path)
    return files