"""
Unit tests for SQLite database operations.
"""

import pytest
from src.database import (
    init_db,
    get_or_create_product,
    save_analysis_session,
    get_all_history,
    delete_history_record,
    record_training_run,
    get_training_runs,
    get_overall_stats
)


def test_database_lifecycle():
    init_db()

    # 1. Product creation
    prod = get_or_create_product("Test Laptop Z", category="Computers", description="A test device")
    assert prod.id is not None
    assert prod.name == "Test Laptop Z"

    # 2. Save analysis session
    reviews = [
        {
            "id": "t1",
            "text": "The camera is great but sound is bad.",
            "rating": 3.5,
            "source": "test",
            "aspects": [
                {"term": "camera", "category": "Camera", "sentiment": "positive", "confidence": 0.95, "sentence": "The camera is great"},
                {"term": "sound", "category": "Audio & Sound", "sentiment": "negative", "confidence": 0.90, "sentence": "sound is bad"}
            ]
        }
    ]

    hist_id = save_analysis_session("Test Laptop Z", reviews, summary_text="Test summary for Laptop Z")
    assert hist_id > 0

    # 3. Verify history retrieval
    history = get_all_history()
    assert any(h["id"] == hist_id for h in history)

    # 4. Training run record
    run_id = record_training_run("sentiment_classifier", "test_arch", 1, 16, 0.001, {"f1": 0.85})
    assert run_id > 0
    runs = get_training_runs()
    assert any(r["id"] == run_id for r in runs)

    # 5. Clean up history record
    deleted = delete_history_record(hist_id)
    assert deleted is True
