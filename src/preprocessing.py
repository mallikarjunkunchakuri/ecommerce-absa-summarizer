"""
Text cleaning, BIO tag alignment, split generation, and dataset reporting module.
"""

from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
import re
import json
import random
import unicodedata
import pandas as pd
import numpy as np
import config
from src.data_loader import parse_semeval_xml, parse_semeval_seg, parse_csv_reviews


def clean_text(text: str) -> str:
    """
    Cleans raw review text:
    - Normalizes unicode characters
    - Strips unwanted HTML markup
    - Normalizes multiple spaces and newlines
    - Preserves contractions, negations (not, don't, wouldn't), and sentence punctuation
    """
    if not text or not isinstance(text, str):
        return ""

    # Normalize unicode
    text = unicodedata.normalize("NFKD", text)

    # Strip HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Standardize curly quotes and apostrophes
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.replace("``", '"').replace("''", '"')

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def tokenize_with_spans(text: str) -> List[Tuple[str, int, int]]:
    """
    Tokenizes text into words/punctuation while preserving character start and end offsets.
    Returns list of (token, start_char, end_char).
    """
    tokens = []
    # Match words, contractions, numbers, and individual punctuation marks
    pattern = re.compile(r"\w+(?:'\w+)?|[^\w\s]")
    for match in pattern.finditer(text):
        tokens.append((match.group(), match.start(), match.end()))
    return tokens


def align_bio_labels(
    text: str,
    aspects: List[Dict[str, Any]]
) -> Tuple[List[str], List[str], List[Tuple[int, int]]]:
    """
    Aligns aspect terms to word tokens to produce standard BIO sequence tags:
    'O' = Outside
    'B-ASP' = Beginning of aspect term
    'I-ASP' = Inside multi-word aspect term

    Returns:
    (tokens, bio_tags, token_spans)
    """
    tokens_with_spans = tokenize_with_spans(text)
    if not tokens_with_spans:
        return [], [], []

    tokens = [t[0] for t in tokens_with_spans]
    spans = [(t[1], t[2]) for t in tokens_with_spans]
    bio_tags = ["O"] * len(tokens)

    # Normalize aspect offsets against the token spans
    for asp in aspects:
        term = asp.get("term", "").strip()
        if not term:
            continue

        start_c = asp.get("from", -1)
        end_c = asp.get("to", -1)

        # Fallback search if offsets are invalid
        if start_c < 0 or end_c <= start_c:
            pattern = re.compile(re.escape(term), re.IGNORECASE)
            m = pattern.search(text)
            if m:
                start_c, end_c = m.start(), m.end()
            else:
                continue

        # Tag tokens that overlap with [start_c, end_c)
        is_first = True
        for idx, (t_start, t_end) in enumerate(spans):
            # Check overlap
            if max(start_c, t_start) < min(end_c, t_end):
                if is_first:
                    bio_tags[idx] = "B-ASP"
                    is_first = False
                else:
                    bio_tags[idx] = "I-ASP"

    return tokens, bio_tags, spans


def prepare_dataset_splits(
    records: List[Dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Splits records into train, validation, and test sets.
    Deduplicates records to prevent data leakage.
    """
    random.seed(random_seed)

    # Clean & Deduplicate by normalized text
    seen_texts = set()
    clean_records = []
    for r in records:
        txt = clean_text(r["text"])
        if not txt:
            continue
        norm_key = txt.lower()
        if norm_key in seen_texts:
            continue
        seen_texts.add(norm_key)

        r_copy = dict(r)
        r_copy["text"] = txt
        clean_records.append(r_copy)

    # Shuffle
    shuffled = list(clean_records)
    random.shuffle(shuffled)

    total = len(shuffled)
    train_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))

    train_data = shuffled[:train_end]
    val_data = shuffled[train_end:val_end]
    test_data = shuffled[val_end:]

    return train_data, val_data, test_data


def generate_dataset_report(
    raw_records: List[Dict[str, Any]],
    train_data: List[Dict[str, Any]],
    val_data: List[Dict[str, Any]],
    test_data: List[Dict[str, Any]],
    output_path: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Computes comprehensive dataset statistics as required by Section 4:
    - Total records
    - Valid and invalid counts
    - Missing values
    - Sentiment distribution
    - Number of unique aspects
    - Number of examples in each split
    """
    total_raw = len(raw_records)
    valid_count = len(train_data) + len(val_data) + len(test_data)
    invalid_or_dup = total_raw - valid_count

    all_aspects = []
    sentiment_dist = {"positive": 0, "negative": 0, "neutral": 0}

    for split in [train_data, val_data, test_data]:
        for item in split:
            for asp in item.get("aspects", []):
                term = asp.get("term", "").strip().lower()
                if term:
                    all_aspects.append(term)
                pol = asp.get("polarity", "neutral").lower()
                sentiment_dist[pol] = sentiment_dist.get(pol, 0) + 1

    unique_aspects = sorted(list(set(all_aspects)))

    report = {
        "total_raw_records": total_raw,
        "valid_deduplicated_records": valid_count,
        "invalid_or_duplicate_records": invalid_or_dup,
        "total_aspect_mentions": len(all_aspects),
        "unique_aspect_terms_count": len(unique_aspects),
        "sentiment_distribution": sentiment_dist,
        "split_counts": {
            "train": len(train_data),
            "validation": len(val_data),
            "test": len(test_data)
        },
        "top_15_aspects": [
            {"term": term, "count": all_aspects.count(term)}
            for term in pd.Series(all_aspects).value_counts().head(15).index.tolist()
        ] if all_aspects else []
    }

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report


def save_processed_splits(
    train_data: List[Dict[str, Any]],
    val_data: List[Dict[str, Any]],
    test_data: List[Dict[str, Any]],
    output_dir: Path = config.PROCESSED_DATA_DIR
):
    """Saves processed train, val, test splits in JSON format."""
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, split in [("train.json", train_data), ("val.json", val_data), ("test.json", test_data)]:
        with open(output_dir / name, "w", encoding="utf-8") as f:
            json.dump(split, f, indent=2)
