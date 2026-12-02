"""
Mandatory Section 11 Test Suite: Verification of Specific Required Reviews.
Tests the exact 5 customer reviews defined in the project specification:
1. "The camera is excellent, but the battery is poor."
2. "The display is bright and beautiful."
3. "The delivery was late, but the product quality is good."
4. "The price is reasonable."
5. "The battery life is average."
"""

import pytest
from src.aspect_extractor import default_aspect_extractor
from src.sentiment_classifier import default_sentiment_classifier
from src.aspect_mapper import default_aspect_mapper
from src.analytics import analyze_reviews_batch


def test_review_1_camera_excellent_battery_poor():
    text = "The camera is excellent, but the battery is poor."
    aspects = default_aspect_extractor.extract_aspects(text)
    terms = [a["term"].lower() for a in aspects]

    # Check multiple aspects extracted
    assert "camera" in terms
    assert "battery" in terms

    # Check different sentiments for different aspects
    cam_sent = default_sentiment_classifier.predict(text, "camera")
    bat_sent = default_sentiment_classifier.predict(text, "battery")

    assert cam_sent["sentiment"] == "positive"
    assert bat_sent["sentiment"] == "negative"


def test_review_2_display_bright_and_beautiful():
    text = "The display is bright and beautiful."
    aspects = default_aspect_extractor.extract_aspects(text)
    terms = [a["term"].lower() for a in aspects]

    assert "display" in terms
    disp_sent = default_sentiment_classifier.predict(text, "display")
    assert disp_sent["sentiment"] == "positive"
    assert default_aspect_mapper.map_aspect("display") == "Display"


def test_review_3_delivery_late_quality_good():
    text = "The delivery was late, but the product quality is good."
    aspects = default_aspect_extractor.extract_aspects(text)
    terms = [a["term"].lower() for a in aspects]

    # Verify both delivery and quality aspects
    deliv_sent = default_sentiment_classifier.predict(text, "delivery")
    qual_sent = default_sentiment_classifier.predict(text, "quality")

    assert deliv_sent["sentiment"] == "negative"
    assert qual_sent["sentiment"] == "positive"


def test_review_4_price_reasonable():
    text = "The price is reasonable."
    aspects = default_aspect_extractor.extract_aspects(text)
    terms = [a["term"].lower() for a in aspects]

    assert "price" in terms
    price_sent = default_sentiment_classifier.predict(text, "price")
    assert price_sent["sentiment"] == "positive"
    assert default_aspect_mapper.map_aspect("price") == "Price"


def test_review_5_battery_life_average():
    text = "The battery life is average."
    aspects = default_aspect_extractor.extract_aspects(text)
    terms = [a["term"].lower() for a in aspects]

    assert any("battery" in t for t in terms)
    bat_sent = default_sentiment_classifier.predict(text, "battery life")
    # 'average' is neutral
    assert bat_sent["sentiment"] == "neutral"


def test_empty_input_handling():
    res = analyze_reviews_batch([{"text": ""}], product_name="Blank Test")
    assert res["total_reviews"] == 0
    assert res["total_aspects"] == 0
    assert "No reviews available" in res["summary"]["overall_summary"]
