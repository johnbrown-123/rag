"""Tests for numeric tool module."""

import pytest
from pathlib import Path
from src.tool_numeric import NumericQuestionDetector, NumericResult, Citation


def test_numeric_question_detection():
    """Test detection of numeric questions."""
    detector = NumericQuestionDetector()
    
    # Numeric questions
    assert detector.is_numeric("What is the total sales?")
    assert detector.is_numeric("How many employees are there?")
    assert detector.is_numeric("What is the average salary?")
    assert detector.is_numeric("Calculate the sum of revenue")
    assert detector.is_numeric("What is the maximum price?")
    
    # Non-numeric questions
    assert not detector.is_numeric("What is machine learning?")
    assert not detector.is_numeric("Explain how AI works")
    assert not detector.is_numeric("Who invented the telephone?")


def test_operation_extraction():
    """Test extraction of operation types from queries."""
    detector = NumericQuestionDetector()
    
    assert detector.extract_operation("What is the total sales?") == "sum"
    assert detector.extract_operation("Calculate the average revenue") == "mean"
    assert detector.extract_operation("Find the maximum value") == "max"
    assert detector.extract_operation("What is the minimum cost?") == "min"
    assert detector.extract_operation("How many items are there?") == "count"
    assert detector.extract_operation("Find the median price") == "median"


def test_numeric_result_creation():
    """Test NumericResult dataclass creation."""
    citations = [Citation(file="test.csv", start_line=0, end_line=100)]
    
    result = NumericResult(
        value=12345.67,
        rows_used=[0, 1, 2, 3],
        operation="SUM(revenue)",
        citations=citations
    )
    
    assert result.value == 12345.67
    assert len(result.rows_used) == 4
    assert result.operation == "SUM(revenue)"
    assert len(result.citations) == 1
    
    # Test to_dict
    result_dict = result.to_dict()
    assert isinstance(result_dict, dict)
    assert result_dict['value'] == 12345.67
    assert result_dict['operation'] == "SUM(revenue)"
