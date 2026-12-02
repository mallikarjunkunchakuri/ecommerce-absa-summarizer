"""
Unit tests for Product Return Status Detection, AI Summary generation, and Database persistence.
"""

import pytest
from src.return_detector import detect_return_status
from src.ai_summary import generate_ai_summary
from src.database import init_db, save_analysis_session, SessionLocal, Review, AnalysisHistory


def test_detect_returned_status():
    text1 = "The camera is great, but the battery died so I returned it."
    res1 = detect_return_status(text1, aspects=[{"term": "battery", "sentiment": "negative"}])
    assert res1["return_status"] == "Returned"
    assert res1["is_returned"] is True
    assert "battery" in (res1["return_reason"] or "").lower()

    text2 = "I requested a full refund immediately because the item was broken."
    res2 = detect_return_status(text2)
    assert res2["return_status"] == "Returned"
    assert res2["is_returned"] is True


def test_detect_exchange_status():
    text = "The screen had dead pixels, so I asked for a replacement."
    res = detect_return_status(text, aspects=[{"term": "screen", "sentiment": "negative"}])
    assert res["return_status"] == "Exchange/Replacement"
    assert res["is_returned"] is True


def test_detect_kept_and_not_returned():
    text_kept = "Super sleek design, definitely keeping this laptop!"
    res_kept = detect_return_status(text_kept)
    assert res_kept["return_status"] == "Kept"
    assert res_kept["is_returned"] is False

    text_regular = "The price is reasonable and shipping was fast."
    res_reg = detect_return_status(text_regular)
    assert res_reg["return_status"] == "Not Returned"
    assert res_reg["is_returned"] is False


def test_ai_summary_generation():
    reviews = [
        {"text": "Great screen, keeping it!", "return_status": "Kept"},
        {"text": "Poor battery, returned it.", "return_status": "Returned", "return_reason": "Battery defect"},
        {"text": "Fast performance.", "return_status": "Not Returned"}
    ]
    summary = generate_ai_summary(reviews, product_name="Test Product")
    assert summary["total_reviews"] == 3
    assert summary["return_count"] == 1
    assert summary["return_rate"] == 33.3
    assert "HIGH RETURN RISK" in summary["return_risk_level"]
    assert "Executive Synthesis" in summary["ai_narrative"]
    assert len(summary["return_reasons"]) > 0


def test_database_return_status_persistence():
    init_db()
    reviews_data = [
        {
            "id": "ret_1",
            "text": "Defective screen so I returned it for a refund.",
            "rating": 1.0,
            "return_status": "Returned",
            "return_reason": "Defective screen",
            "source": "test",
            "aspects": [
                {"term": "screen", "category": "Display", "sentiment": "negative", "confidence": 0.95, "sentence": "Defective screen"}
            ]
        },
        {
            "id": "ret_2",
            "text": "Great laptop, keeping it.",
            "rating": 5.0,
            "return_status": "Kept",
            "return_reason": None,
            "source": "test",
            "aspects": [
                {"term": "laptop", "category": "Quality", "sentiment": "positive", "confidence": 0.90, "sentence": "Great laptop"}
            ]
        }
    ]

    hist_id = save_analysis_session("Test Return Laptop", reviews_data, summary_text="Test Return summary")
    assert hist_id > 0

    session = SessionLocal()
    try:
        h = session.query(AnalysisHistory).filter(AnalysisHistory.id == hist_id).first()
        assert h is not None
        assert h.returned_count == 1
        assert h.return_rate == 50.0

        rev = session.query(Review).filter(Review.review_text.contains("Defective screen so I returned it")).first()
        assert rev is not None
        assert rev.return_status == "Returned"
        assert rev.return_reason == "Defective screen"
    finally:
        session.close()
