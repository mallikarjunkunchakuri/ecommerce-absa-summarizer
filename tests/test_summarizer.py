"""
Unit tests for Model D: Review Summarizer.
"""

import pytest
from src.summarizer import default_summarizer


def test_summarizer_empty_input():
    res = default_summarizer.summarize([], product_name="Test Product")
    assert "No reviews available" in res["overall_summary"]
    assert res["total_reviews"] == 0
    assert res["positive_highlights"] == []


def test_summarizer_reflects_source_evidence():
    records = [
        {
            "id": "1",
            "text": "The camera is excellent, but the battery drains quickly.",
            "aspects": [
                {"term": "camera", "category": "Camera", "sentiment": "positive", "sentence": "The camera is excellent"},
                {"term": "battery", "category": "Battery", "sentiment": "negative", "sentence": "the battery drains quickly"}
            ]
        },
        {
            "id": "2",
            "text": "The camera takes beautiful pictures.",
            "aspects": [
                {"term": "camera", "category": "Camera", "sentiment": "positive", "sentence": "The camera takes beautiful pictures"}
            ]
        }
    ]

    summary = default_summarizer.summarize(records, product_name="SuperCamera Phone")

    assert summary["total_reviews"] == 2
    assert summary["total_aspects"] == 3
    assert "Camera" in summary["aspect_breakdown"]
    assert summary["aspect_breakdown"]["Camera"]["positive_count"] == 2
    assert summary["aspect_breakdown"]["Battery"]["negative_count"] == 1

    # Check that positive highlights includes Camera
    pos_cats = [h["category"] for h in summary["positive_highlights"]]
    assert "Camera" in pos_cats

    # Check complaints includes Battery
    neg_cats = [c["category"] for c in summary["common_complaints"]]
    assert "Battery" in neg_cats
