"""Tests for context packing module."""

import pytest
from src.pack import ContextPacker, PackedContext
from src.retrieve import Passage


def test_packed_context_creation():
    """Test PackedContext dataclass."""
    passages = [
        Passage(chunk_id=0, text="test", score=0.9, file="test.txt")
    ]
    
    packed = PackedContext(
        context="test context",
        passages=passages,
        total_tokens=100,
        query_tokens=10,
        num_passages=1
    )
    
    assert packed.total_tokens == 100
    assert packed.query_tokens == 10
    assert packed.num_passages == 1
    assert len(packed.passages) == 1


def test_context_packer_initialization():
    """Test ContextPacker initialization."""
    packer = ContextPacker(budget=1200)
    
    assert packer.budget == 1200
    assert packer.novelty_weight == 0.3
    assert packer.diversity_weight == 0.2


def test_packer_with_empty_passages():
    """Test packing with no passages."""
    packer = ContextPacker(budget=1200)
    packed = packer.pack([], "test query")
    
    assert packed.num_passages == 0
    assert packed.context == ""
    assert packed.total_tokens == 0

