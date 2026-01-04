"""Tests for reranker module."""

import pytest
from src.rerank import CrossEncoderReranker, TrainingExample
from src.retrieve import Passage


def test_training_example_creation():
    """Test TrainingExample dataclass."""
    example = TrainingExample(
        query="What is AI?",
        positive="Artificial Intelligence is...",
        negative="Unrelated text",
        score=1.0
    )
    
    assert example.query == "What is AI?"
    assert example.score == 1.0
    assert len(example.positive) > 0


def test_reranker_initialization():
    """Test CrossEncoderReranker initialization."""
    reranker = CrossEncoderReranker(device="cpu")
    
    assert reranker.device == "cpu"
    assert reranker.model is None  # Not loaded yet

