"""
Aspect Term Extractor (Model A).
Provides sequence-tagging models (Baseline CRF/LogisticRegression & Transformer Token Classification)
to identify aspect terms with character offsets and BIO tags.
"""

from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
import os
import re
import joblib
import numpy as np
import nltk
from nltk import pos_tag
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
import config
from src.preprocessing import tokenize_with_spans, clean_text

# Ensure NLTK resources
try:
    nltk.data.find("taggers/averaged_perceptron_tagger")
except LookupError:
    nltk.download("averaged_perceptron_tagger", quiet=True)
    nltk.download("averaged_perceptron_tagger_eng", quiet=True)


def word2features(sent_tokens: List[Tuple[str, str]], i: int) -> Dict[str, Any]:
    """
    Extracts rich linguistic features for token classification:
    - Current token surface form, lowercase, shape
    - Suffixes/prefixes
    - Part-of-speech (POS) tag
    - Context window (-1, +1, -2, +2)
    """
    word, postag = sent_tokens[i]

    features = {
        "bias": 1.0,
        "word.lower()": word.lower(),
        "word[-3:]": word[-3:],
        "word[-2:]": word[-2:],
        "word[:3]": word[:3],
        "word.isupper()": word.isupper(),
        "word.istitle()": word.istitle(),
        "word.isdigit()": word.isdigit(),
        "postag": postag,
        "postag[:2]": postag[:2],
    }

    # Left context (i - 1)
    if i > 0:
        word1, postag1 = sent_tokens[i - 1]
        features.update({
            "-1:word.lower()": word1.lower(),
            "-1:word.istitle()": word1.istitle(),
            "-1:postag": postag1,
            "-1:postag[:2]": postag1[:2],
        })
    else:
        features["BOS"] = True

    # Right context (i + 1)
    if i < len(sent_tokens) - 1:
        word1, postag1 = sent_tokens[i + 1]
        features.update({
            "+1:word.lower()": word1.lower(),
            "+1:word.istitle()": word1.istitle(),
            "+1:postag": postag1,
            "+1:postag[:2]": postag1[:2],
        })
    else:
        features["EOS"] = True

    return features


class BaselineAspectExtractor:
    """
    Feature-engineered sequence tagger for Aspect Term Extraction using scikit-learn.
    Trains in seconds on CPU and provides reliable BIO token labeling.
    """

    def __init__(self):
        self.vectorizer = DictVectorizer(sparse=True)
        self.classifier = LogisticRegression(max_iter=300, class_weight="balanced", random_state=42)
        self.is_trained = False

    def fit(self, annotated_records: List[Dict[str, Any]]):
        """
        Trains the extractor on annotated records.
        """
        from src.preprocessing import align_bio_labels

        X_features = []
        y_labels = []

        for record in annotated_records:
            text = record["text"]
            aspects = record.get("aspects", [])
            tokens, bio_tags, spans = align_bio_labels(text, aspects)
            if not tokens:
                continue

            # Tag POS
            pos_tags = pos_tag(tokens)
            for i in range(len(tokens)):
                feats = word2features(pos_tags, i)
                X_features.append(feats)
                y_labels.append(bio_tags[i])

        if not X_features:
            raise ValueError("No training features could be extracted.")

        X_matrix = self.vectorizer.fit_transform(X_features)
        self.classifier.fit(X_matrix, y_labels)
        self.is_trained = True

    def predict_tokens(self, tokens: List[str]) -> List[str]:
        if not self.is_trained:
            return ["O"] * len(tokens)
        pos_tags = pos_tag(tokens)
        feats = [word2features(pos_tags, i) for i in range(len(tokens))]
        X = self.vectorizer.transform(feats)
        return list(self.classifier.predict(X))

    def extract_aspects(self, text: str) -> List[Dict[str, Any]]:
        """
        Extracts aspect terms and their character spans from raw text.
        """
        text = clean_text(text)
        tokens_with_spans = tokenize_with_spans(text)
        if not tokens_with_spans:
            return []

        tokens = [t[0] for t in tokens_with_spans]
        spans = [(t[1], t[2]) for t in tokens_with_spans]

        if not self.is_trained:
            # Fallback to noun phrases / lexicon when model artifact isn't yet trained
            return self._heuristic_extract(text, tokens_with_spans)

        pred_labels = self.predict_tokens(tokens)

        aspects = []
        current_term_tokens = []
        current_start = -1
        current_end = -1

        for idx, (token, label, (s_start, s_end)) in enumerate(zip(tokens, pred_labels, spans)):
            if label == "B-ASP" or (label == "I-ASP" and not current_term_tokens):
                if current_term_tokens:
                    aspect_term = text[current_start:current_end].strip()
                    if aspect_term and len(aspect_term) > 1 and re.search(r"\w", aspect_term):
                        aspects.append({
                            "term": aspect_term,
                            "start_char": current_start,
                            "end_char": current_end,
                            "confidence": 0.88
                        })
                current_term_tokens = [token]
                current_start = s_start
                current_end = s_end
            elif label == "I-ASP" and current_term_tokens:
                current_term_tokens.append(token)
                current_end = s_end
            else:
                if current_term_tokens:
                    aspect_term = text[current_start:current_end].strip()
                    if aspect_term and len(aspect_term) > 1 and re.search(r"\w", aspect_term):
                        aspects.append({
                            "term": aspect_term,
                            "start_char": current_start,
                            "end_char": current_end,
                            "confidence": 0.88
                        })
                    current_term_tokens = []
                    current_start = -1
                    current_end = -1

        if current_term_tokens:
            aspect_term = text[current_start:current_end].strip()
            if aspect_term and len(aspect_term) > 1 and re.search(r"\w", aspect_term):
                aspects.append({
                    "term": aspect_term,
                    "start_char": current_start,
                    "end_char": current_end,
                    "confidence": 0.88
                })

        return aspects

    def _heuristic_extract(self, text: str, tokens_with_spans: List[Tuple[str, int, int]]) -> List[Dict[str, Any]]:
        """Fallback noun/lexicon candidate extractor used prior to initial training."""
        aspects = []
        tokens = [t[0] for t in tokens_with_spans]
        pos_tags = pos_tag(tokens)

        # Match nouns or known aspect category keywords
        all_keywords = set()
        for kw_list in config.ASPECT_CATEGORIES.values():
            for kw in kw_list:
                all_keywords.add(kw.lower())

        # Check multi-word keywords first
        text_lower = text.lower()
        matched_spans = set()

        for kw in sorted(all_keywords, key=len, reverse=True):
            if " " in kw:
                pattern = re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE)
                for m in pattern.finditer(text):
                    s_span = (m.start(), m.end())
                    if not any(max(s_span[0], ms[0]) < min(s_span[1], ms[1]) for ms in matched_spans):
                        matched_spans.add(s_span)
                        aspects.append({
                            "term": text[m.start():m.end()],
                            "start_char": m.start(),
                            "end_char": m.end(),
                            "confidence": 0.75
                        })

        # Check single-word nouns or keywords
        for (token, tag), (start, end) in zip(pos_tags, [t[1:] for t in tokens_with_spans]):
            span = (start, end)
            if any(max(span[0], ms[0]) < min(span[1], ms[1]) for ms in matched_spans):
                continue
            if token.lower() in all_keywords or (tag.startswith("NN") and len(token) > 2 and token.lower() not in ["thing", "stuff", "one"]):
                aspects.append({
                    "term": token,
                    "start_char": start,
                    "end_char": end,
                    "confidence": 0.70
                })

        return aspects

    def save(self, filepath: Path):
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vectorizer": self.vectorizer, "classifier": self.classifier, "is_trained": self.is_trained}, filepath)

    def load(self, filepath: Path):
        if not Path(filepath).exists():
            return False
        data = joblib.load(filepath)
        self.vectorizer = data["vectorizer"]
        self.classifier = data["classifier"]
        self.is_trained = data.get("is_trained", True)
        return True


class AspectExtractorPipeline:
    """
    Unified manager for aspect extraction. Automatically attempts to load
    trained models and provides inference with graceful fallbacks.
    """

    def __init__(self):
        self.baseline = BaselineAspectExtractor()
        self.active_model = "heuristic"
        self._load_active_model()

    def _load_active_model(self):
        if config.BASELINE_ASPECT_MODEL_PATH.exists():
            success = self.baseline.load(config.BASELINE_ASPECT_MODEL_PATH)
            if success:
                self.active_model = "baseline"

    def extract_aspects(self, text: str) -> List[Dict[str, Any]]:
        results = self.baseline.extract_aspects(text)
        for r in results:
            r["extractor_model"] = self.active_model
        return results


# Global singleton pipeline
default_aspect_extractor = AspectExtractorPipeline()
