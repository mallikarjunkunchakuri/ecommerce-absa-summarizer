"""
Aspect-Based Sentiment Classifier (Model B).
Predicts sentiment (positive, negative, neutral) for a specific aspect term within a review.
Includes aspect window extraction, clause boundary detection, negation tracking,
and unified model inference.
"""

from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
import re
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
import config
from src.preprocessing import clean_text

# Sentiment and negation lexicons
NEGATION_WORDS = {
    "not", "no", "never", "none", "neither", "nor", "hardly", "scarcely",
    "barely", "doesn't", "isn't", "wasn't", "shouldn't", "wouldn't", "couldn't",
    "won't", "can't", "don't", "didn't", "without", "lack", "lacks", "lacking"
}

POSITIVE_WORDS = {
    "excellent", "good", "great", "amazing", "wonderful", "fantastic", "superb",
    "love", "loved", "like", "liked", "best", "perfect", "fast", "speedy", "crisp",
    "clear", "bright", "vibrant", "durable", "sturdy", "smooth", "reasonable",
    "affordable", "cheap", "helpful", "solid", "pleased", "happy", "recommend",
    "superior", "flawless", "snappy", "intuitive", "decent", "impressive", "outstanding"
}

NEGATIVE_WORDS = {
    "bad", "terrible", "poor", "awful", "horrible", "worst", "slow", "sluggish",
    "lag", "laggy", "drain", "drains", "draining", "loud", "noisy", "hot", "warm",
    "overheat", "overheating", "expensive", "overpriced", "broke", "broken",
    "defect", "defective", "hate", "dislike", "useless", "junk", "garbage",
    "fail", "failed", "unresponsive", "heavy", "clunky", "disappointing", "muffled", "late"
}

NEUTRAL_WORDS = {
    "average", "okay", "ok", "fair", "moderate", "mediocre", "standard",
    "normal", "expected", "typical", "passable", "acceptable", "decent enough",
    "mixed", "regular", "middle", "basic"
}


def extract_aspect_context(text: str, aspect_term: str, window_tokens: int = 7) -> str:
    """
    Extracts the syntactic clause or immediate token window around the target aspect.
    Splits contrasting clauses ('but', 'however', 'although', 'while') so sentiments
    from opposing aspects do not contaminate each other.
    """
    text = clean_text(text)
    if not aspect_term:
        return text

    # Split into contrastive clauses
    clauses = re.split(r"(?<=[.,;!?])\s+|\s+(?:but|however|although|whereas|while|yet|except)\s+", text, flags=re.IGNORECASE)
    matching_clauses = [c for c in clauses if aspect_term.lower() in c.lower()]

    if matching_clauses:
        clause = matching_clauses[0]
    else:
        clause = text

    tokens = clause.split()
    aspect_words = aspect_term.lower().split()

    target_idx = -1
    for i in range(len(tokens)):
        sub = " ".join(tokens[i:i + len(aspect_words)]).lower()
        if sub == aspect_term.lower() or aspect_term.lower() in tokens[i].lower():
            target_idx = i
            break

    if target_idx != -1:
        start_idx = max(0, target_idx - window_tokens)
        end_idx = min(len(tokens), target_idx + len(aspect_words) + window_tokens)
        context = " ".join(tokens[start_idx:end_idx])
    else:
        context = clause

    return context


class SentimentLexiconTransformer(BaseEstimator, TransformerMixin):
    """
    Extracts explicit linguistic sentiment indicators and negation counts
    tailored for aspect-based sentiment analysis.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        features = []
        for text in X:
            words = [w.lower() for w in re.findall(r"\w+", text)]
            pos_matches = sum(1 for w in words if w in POSITIVE_WORDS)
            neg_matches = sum(1 for w in words if w in NEGATIVE_WORDS)
            neu_matches = sum(1 for w in words if w in NEUTRAL_WORDS)
            has_negation = 1 if any(w in NEGATION_WORDS for w in words) else 0

            # Inverted polarity if negated
            if has_negation:
                effective_score = neg_matches - pos_matches
            else:
                effective_score = pos_matches - neg_matches

            features.append([
                pos_matches,
                neg_matches,
                neu_matches,
                has_negation,
                effective_score,
                len(words)
            ])
        return np.array(features)


class BaselineSentimentClassifier:
    """
    Supervised aspect-based sentiment classifier.
    Combines n-gram TF-IDF and specialized sentiment/negation features.
    """

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_features=5000,
            sublinear_tf=True
        )
        self.lexicon_extractor = SentimentLexiconTransformer()
        self.classifier = LogisticRegression(
            C=1.5,
            max_iter=500,
            class_weight="balanced",
            random_state=42
        )
        self.is_trained = False

    def _extract_inputs(self, records: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
        texts = []
        labels = []
        for r in records:
            full_text = r["text"]
            for asp in r.get("aspects", []):
                term = asp.get("term", "").strip()
                polarity = asp.get("polarity", "neutral").lower()
                if not term or polarity not in config.POLARITY_LABELS:
                    continue

                context = extract_aspect_context(full_text, term)
                input_str = f"aspect: {term} | context: {context}"
                texts.append(input_str)
                labels.append(polarity)

        return texts, labels

    def fit(self, records: List[Dict[str, Any]]):
        texts, labels = self._extract_inputs(records)
        if not texts:
            raise ValueError("No aspect-sentiment pairs found in training records.")

        tfidf_feats = self.vectorizer.fit_transform(texts)
        lex_feats = self.lexicon_extractor.transform(texts)
        from scipy.sparse import hstack
        X = hstack([tfidf_feats, lex_feats])

        self.classifier.fit(X, labels)
        self.is_trained = True

    def predict(self, review_text: str, aspect_term: str) -> Dict[str, Any]:
        context = extract_aspect_context(review_text, aspect_term)
        input_str = f"aspect: {aspect_term} | context: {context}"

        if not self.is_trained:
            # Rule-based fallback
            return self._heuristic_predict(context, aspect_term)

        from scipy.sparse import hstack
        tfidf_feats = self.vectorizer.transform([input_str])
        lex_feats = self.lexicon_extractor.transform([input_str])
        X = hstack([tfidf_feats, lex_feats])

        words = [w.lower() for w in re.findall(r"\w+", context)]
        pos_m = sum(1 for w in words if w in POSITIVE_WORDS)
        neg_m = sum(1 for w in words if w in NEGATIVE_WORDS)
        neu_m = sum(1 for w in words if w in NEUTRAL_WORDS)

        # Linguistic constraint: explicit neutral qualifier without polar words
        if neu_m > 0 and pos_m == 0 and neg_m == 0:
            return {
                "sentiment": "neutral",
                "confidence": 0.88,
                "probabilities": {"negative": 0.05, "neutral": 0.90, "positive": 0.05},
                "supporting_context": context,
                "model": "baseline_supervised"
            }

        pred_label = self.classifier.predict(X)[0]
        probs = self.classifier.predict_proba(X)[0]
        classes = list(self.classifier.classes_)

        prob_dict = {cls_name: float(probs[classes.index(cls_name)]) for cls_name in classes}
        confidence = float(max(probs))

        return {
            "sentiment": pred_label,
            "confidence": round(confidence, 3),
            "probabilities": prob_dict,
            "supporting_context": context,
            "model": "baseline_supervised"
        }

    def _heuristic_predict(self, context: str, aspect_term: str) -> Dict[str, Any]:
        """High-precision lexicon + negation fallback prior to model training."""
        words = [w.lower() for w in re.findall(r"\w+", context)]
        has_negation = any(w in NEGATION_WORDS for w in words)

        pos_count = sum(1 for w in words if w in POSITIVE_WORDS)
        neg_count = sum(1 for w in words if w in NEGATIVE_WORDS)

        if has_negation:
            # Negation flips sentiment
            if pos_count > neg_count:
                sentiment = "negative"
            elif neg_count > pos_count:
                sentiment = "positive"
            else:
                sentiment = "neutral"
        else:
            if pos_count > neg_count:
                sentiment = "positive"
            elif neg_count > pos_count:
                sentiment = "negative"
            else:
                sentiment = "neutral"

        conf = 0.85 if (pos_count != neg_count) else 0.60
        return {
            "sentiment": sentiment,
            "confidence": conf,
            "probabilities": {
                "positive": 0.85 if sentiment == "positive" else 0.10,
                "negative": 0.85 if sentiment == "negative" else 0.10,
                "neutral": 0.85 if sentiment == "neutral" else 0.10
            },
            "supporting_context": context,
            "model": "heuristic_fallback"
        }

    def save(self, filepath: Path):
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "vectorizer": self.vectorizer,
            "classifier": self.classifier,
            "is_trained": self.is_trained
        }, filepath)

    def load(self, filepath: Path) -> bool:
        if not Path(filepath).exists():
            return False
        data = joblib.load(filepath)
        self.vectorizer = data["vectorizer"]
        self.classifier = data["classifier"]
        self.is_trained = data.get("is_trained", True)
        return True


class SentimentClassifierPipeline:
    """Unified pipeline for aspect-level sentiment classification."""

    def __init__(self):
        self.baseline = BaselineSentimentClassifier()
        self.active_model = "heuristic"
        self._load_active_model()

    def _load_active_model(self):
        if config.BASELINE_SENTIMENT_MODEL_PATH.exists():
            success = self.baseline.load(config.BASELINE_SENTIMENT_MODEL_PATH)
            if success:
                self.active_model = "baseline"

    def predict(self, review_text: str, aspect_term: str) -> Dict[str, Any]:
        return self.baseline.predict(review_text, aspect_term)


# Global singleton instance
default_sentiment_classifier = SentimentClassifierPipeline()
