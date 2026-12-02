"""
Unit tests for Model A: Aspect Term Extractor.
"""

import pytest
from src.aspect_extractor import BaselineAspectExtractor, default_aspect_extractor
import config


def test_aspect_extractor_multiple_aspects():
    text = "The camera is excellent, but the battery is poor."
    aspects = default_aspect_extractor.extract_aspects(text)
    terms = [a["term"].lower() for a in aspects]

    assert len(terms) >= 2
    assert "camera" in terms
    assert "battery" in terms


def test_aspect_extractor_character_offsets():
    text = "The display is bright and beautiful."
    aspects = default_aspect_extractor.extract_aspects(text)
    assert len(aspects) >= 1
    for asp in aspects:
        start = asp["start_char"]
        end = asp["end_char"]
        extracted_slice = text[start:end]
        assert extracted_slice.lower() == asp["term"].lower()


def test_model_artifact_loading(tmp_path):
    extractor = BaselineAspectExtractor()
    save_path = tmp_path / "test_model.joblib"
    extractor.save(save_path)
    assert save_path.exists()

    new_extractor = BaselineAspectExtractor()
    loaded = new_extractor.load(save_path)
    assert loaded is True
