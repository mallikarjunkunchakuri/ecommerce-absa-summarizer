"""
Unit tests for Model B: Aspect-Based Sentiment Classifier.
"""

import pytest
from src.sentiment_classifier import (
    default_sentiment_classifier,
    extract_aspect_context,
    BaselineSentimentClassifier
)


def test_extract_aspect_context_splits_contrasting_clauses():
    text = "The camera is excellent, but the battery is terrible."
    cam_ctx = extract_aspect_context(text, "camera")
    bat_ctx = extract_aspect_context(text, "battery")

    assert "camera" in cam_ctx.lower()
    assert "battery" in bat_ctx.lower()
    assert "terrible" not in cam_ctx.lower()


def test_distinct_sentiments_in_same_sentence():
    text = "The camera is excellent, but the battery is poor."
    cam_sent = default_sentiment_classifier.predict(text, "camera")
    bat_sent = default_sentiment_classifier.predict(text, "battery")

    assert cam_sent["sentiment"] == "positive"
    assert bat_sent["sentiment"] == "negative"


def test_negation_flips_sentiment():
    text_pos = "The battery life is good."
    text_neg = "The battery life is not good."

    res_pos = default_sentiment_classifier.predict(text_pos, "battery life")
    res_neg = default_sentiment_classifier.predict(text_neg, "battery life")

    assert res_pos["sentiment"] == "positive"
    assert res_neg["sentiment"] == "negative"


def test_missing_model_graceful_fallback():
    # An untrained classifier should still provide heuristic predictions rather than crashing
    classifier = BaselineSentimentClassifier()
    assert not classifier.is_trained
    res = classifier.predict("The sound is awful.", "sound")
    assert res["sentiment"] == "negative"
    assert res["confidence"] > 0
