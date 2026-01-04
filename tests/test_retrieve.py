"""Tests for retrieval module."""

import pytest
from pathlib import Path
from src.retrieve import Passage, HybridRetriever
from src.utils import Chunk, MetadataStore, save_pickle


def test_passage_creation():
    """Test Passage dataclass creation and conversion."""
    passage = Passage(
        chunk_id=0,
        text="Test passage",
        score=0.9,
        file="test.txt",
        retrieval_method="dense"
    )
    
    assert passage.chunk_id == 0
    assert passage.text == "Test passage"
    assert passage.score == 0.9
    assert passage.retrieval_method == "dense"
    
    # Test to_dict
    passage_dict = passage.to_dict()
    assert isinstance(passage_dict, dict)
    assert passage_dict['text'] == "Test passage"
    
    # Test from_dict
    passage2 = Passage.from_dict(passage_dict)
    assert passage2.text == passage.text
    assert passage2.score == passage.score


def test_passage_score_comparison():
    """Test that passages can be sorted by score."""
    passages = [
        Passage(chunk_id=0, text="low", score=0.3, file="test.txt"),
        Passage(chunk_id=1, text="high", score=0.9, file="test.txt"),
        Passage(chunk_id=2, text="medium", score=0.6, file="test.txt")
    ]
    
    sorted_passages = sorted(passages, key=lambda p: p.score, reverse=True)
    
    assert sorted_passages[0].text == "high"
    assert sorted_passages[1].text == "medium"
    assert sorted_passages[2].text == "low"
