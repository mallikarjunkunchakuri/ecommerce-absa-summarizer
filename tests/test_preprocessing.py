"""
Unit tests for data preprocessing, text cleaning, BIO label alignment, and splits.
"""

import pytest
from src.preprocessing import (
    clean_text,
    tokenize_with_spans,
    align_bio_labels,
    prepare_dataset_splits
)


def test_clean_text_removes_html_and_preserves_negations():
    raw_html = "<p>The screen is <b>not</b> good, but battery won't drain.</p>"
    cleaned = clean_text(raw_html)
    assert "<p>" not in cleaned
    assert "<b>" not in cleaned
    assert "not" in cleaned
    assert "won't" in cleaned
    assert "screen is not good, but battery won't drain." in cleaned


def test_tokenize_with_spans():
    text = "Great camera, fast battery charging."
    tokens_spans = tokenize_with_spans(text)
    assert len(tokens_spans) > 0
    # Verify each span matches the token in text
    for tok, start, end in tokens_spans:
        assert text[start:end] == tok


def test_align_bio_labels():
    text = "The battery life is poor, but the display is amazing."
    aspects = [
        {"term": "battery life", "from": 4, "to": 16},
        {"term": "display", "from": 35, "to": 42}
    ]
    tokens, bio_tags, spans = align_bio_labels(text, aspects)

    assert "B-ASP" in bio_tags
    assert "I-ASP" in bio_tags
    assert "O" in bio_tags

    # Check that 'battery' has B-ASP and 'life' has I-ASP
    b_idx = tokens.index("battery")
    assert bio_tags[b_idx] == "B-ASP"
    assert bio_tags[b_idx + 1] == "I-ASP"


def test_prepare_dataset_splits_no_leakage():
    records = [
        {"text": f"Review number {i} with unique content", "aspects": []}
        for i in range(100)
    ]
    # Add a duplicate
    records.append({"text": "Review number 0 with unique content", "aspects": []})

    train, val, test = prepare_dataset_splits(records, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)

    assert len(train) == 70
    assert len(val) == 15
    assert len(test) == 15

    # Check no overlap between splits
    train_texts = {r["text"] for r in train}
    val_texts = {r["text"] for r in val}
    test_texts = {r["text"] for r in test}

    assert len(train_texts.intersection(val_texts)) == 0
    assert len(train_texts.intersection(test_texts)) == 0
    assert len(val_texts.intersection(test_texts)) == 0
