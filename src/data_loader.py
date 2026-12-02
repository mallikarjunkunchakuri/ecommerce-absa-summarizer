"""
Data loader module for SemEval XML, ABSA-PyTorch SEG, Amazon JSONL, and user CSV/JSON formats.
"""

from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import xml.etree.ElementTree as ET
import json
import re
import pandas as pd
import config


def parse_semeval_xml(xml_path: Path) -> List[Dict[str, Any]]:
    """
    Parses SemEval-2014 XML annotation files.
    Returns list of dicts:
    [
        {
            "id": "2339",
            "text": "I charge it at night and skip taking the cord with me...",
            "aspects": [
                {"term": "cord", "polarity": "neutral", "from": 41, "to": 45},
                ...
            ]
        }
    ]
    """
    if not Path(xml_path).exists():
        raise FileNotFoundError(f"XML file not found: {xml_path}")

    tree = ET.parse(xml_path)
    root = tree.getroot()

    records = []
    for sentence in root.findall(".//sentence"):
        sent_id = sentence.attrib.get("id", "")
        text_el = sentence.find("text")
        if text_el is None or not text_el.text:
            continue
        text = text_el.text.strip()
        if not text:
            continue

        aspects = []
        aspect_terms = sentence.findall(".//aspectTerm")
        for a in aspect_terms:
            term = a.attrib.get("term", "").strip()
            raw_pol = a.attrib.get("polarity", "neutral").lower()
            polarity = config.POLARITY_MAP.get(raw_pol, "neutral")

            from_idx = int(a.attrib.get("from", -1))
            to_idx = int(a.attrib.get("to", -1))

            if term:
                # Validate and recalibrate offsets if needed
                if from_idx >= 0 and to_idx > from_idx:
                    extracted_slice = text[from_idx:to_idx]
                    if extracted_slice.lower() != term.lower():
                        # Find actual position
                        found = text.lower().find(term.lower())
                        if found != -1:
                            from_idx = found
                            to_idx = found + len(term)
                else:
                    found = text.lower().find(term.lower())
                    if found != -1:
                        from_idx = found
                        to_idx = found + len(term)

                aspects.append({
                    "term": term,
                    "polarity": polarity,
                    "from": from_idx,
                    "to": to_idx
                })

        records.append({
            "id": sent_id,
            "text": text,
            "aspects": aspects
        })

    return records


def parse_semeval_seg(seg_path: Path) -> List[Dict[str, Any]]:
    """
    Parses 3-line SEG format (ABSA-PyTorch standard):
    Line 1: text containing $T$
    Line 2: target aspect term
    Line 3: polarity (-1, 0, 1)
    """
    if not Path(seg_path).exists():
        raise FileNotFoundError(f"SEG file not found: {seg_path}")

    with open(seg_path, "r", encoding="utf-8", errors="replace") as f:
        lines = [line.strip() for line in f if line.strip()]

    records_map: Dict[str, Dict[str, Any]] = {}
    i = 0
    idx_counter = 1

    while i + 2 < len(lines):
        masked_text = lines[i]
        aspect_term = lines[i + 1]
        raw_polarity = lines[i + 2]
        i += 3

        polarity = config.POLARITY_MAP.get(raw_polarity, "neutral")
        reconstructed_text = masked_text.replace("$T$", aspect_term)

        # Find offset of aspect_term in reconstructed_text
        from_idx = reconstructed_text.find(aspect_term)
        to_idx = from_idx + len(aspect_term) if from_idx != -1 else -1

        aspect_dict = {
            "term": aspect_term,
            "polarity": polarity,
            "from": from_idx,
            "to": to_idx
        }

        # Deduplicate sentences while merging multiple aspect annotations
        clean_text_key = re.sub(r"\s+", " ", reconstructed_text).strip()
        if clean_text_key not in records_map:
            records_map[clean_text_key] = {
                "id": str(idx_counter),
                "text": reconstructed_text,
                "aspects": []
            }
            idx_counter += 1

        records_map[clean_text_key]["aspects"].append(aspect_dict)

    return list(records_map.values())


def parse_amazon_jsonl(jsonl_path: Path, max_records: Optional[int] = 5000) -> List[Dict[str, Any]]:
    """
    Parses Amazon reviews JSON/JSONL dataset.
    Extracts text, ratings, review IDs.
    """
    if not Path(jsonl_path).exists():
        raise FileNotFoundError(f"JSONL file not found: {jsonl_path}")

    records = []
    with open(jsonl_path, "r", encoding="utf-8", errors="replace") as f:
        for idx, line in enumerate(f):
            if max_records and idx >= max_records:
                break
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                text = item.get("text") or item.get("review_text") or item.get("reviewText") or ""
                text = text.strip()
                if not text:
                    continue

                rating = item.get("label") or item.get("rating") or item.get("overall")
                try:
                    rating = float(rating) if rating is not None else None
                except ValueError:
                    rating = None

                records.append({
                    "id": str(item.get("id", f"amz_{idx}")),
                    "text": text,
                    "rating": rating,
                    "aspects": []
                })
            except Exception:
                continue

    return records


def parse_csv_reviews(
    csv_path: Path,
    text_col: Optional[str] = None,
    rating_col: Optional[str] = None
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Loads generic CSV file, auto-detects or accepts user-specified column names,
    validates rows, and returns records along with column statistics.
    """
    if not Path(csv_path).exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    # Detect text column if not provided
    candidate_text_cols = ["review_text", "text", "review", "content", "body", "comment", "reviewText"]
    if not text_col:
        for c in candidate_text_cols:
            if c in df.columns:
                text_col = c
                break
        if not text_col:
            # Fall back to first string column with average length > 15
            for c in df.columns:
                if df[c].dtype == object and df[c].astype(str).str.len().mean() > 15:
                    text_col = c
                    break

    if not text_col or text_col not in df.columns:
        raise ValueError(f"Could not identify a review text column in CSV. Available columns: {list(df.columns)}")

    # Detect rating column if not provided
    candidate_rating_cols = ["rating", "score", "stars", "overall", "label"]
    if not rating_col:
        for c in candidate_rating_cols:
            if c in df.columns:
                rating_col = c
                break

    records = []
    valid_count = 0
    invalid_count = 0

    for idx, row in df.iterrows():
        raw_text = row[text_col]
        if pd.isna(raw_text) or not str(raw_text).strip():
            invalid_count += 1
            continue

        text = str(raw_text).strip()
        rating = None
        if rating_col and rating_col in df.columns and not pd.isna(row[rating_col]):
            try:
                rating = float(row[rating_col])
            except ValueError:
                rating = None

        records.append({
            "id": str(row.get("id", idx)),
            "text": text,
            "rating": rating,
            "aspects": []
        })
        valid_count += 1

    stats = {
        "total_rows": len(df),
        "valid_records": valid_count,
        "invalid_records": invalid_count,
        "text_column": text_col,
        "rating_column": rating_col,
        "columns": list(df.columns)
    }

    return records, stats


def create_sample_datasets():
    """
    Generates rich sample datasets in data/samples/ for instant demo and unit testing.
    Includes aspect-annotated reviews and unannotated e-commerce reviews with star ratings.
    """
    sample_annotated = [
        {
            "id": "s1",
            "text": "The camera is excellent, but the battery is poor.",
            "aspects": [
                {"term": "camera", "polarity": "positive", "from": 4, "to": 10},
                {"term": "battery", "polarity": "negative", "from": 33, "to": 40}
            ]
        },
        {
            "id": "s2",
            "text": "The battery life is poor, but the display is amazing.",
            "aspects": [
                {"term": "battery life", "polarity": "negative", "from": 4, "to": 16},
                {"term": "display", "polarity": "positive", "from": 35, "to": 42}
            ]
        },
        {
            "id": "s3",
            "text": "The camera takes beautiful pictures, and the price is reasonable.",
            "aspects": [
                {"term": "camera", "polarity": "positive", "from": 4, "to": 10},
                {"term": "price", "polarity": "positive", "from": 45, "to": 50}
            ]
        },
        {
            "id": "s4",
            "text": "The display is bright and beautiful.",
            "aspects": [
                {"term": "display", "polarity": "positive", "from": 4, "to": 11}
            ]
        },
        {
            "id": "s5",
            "text": "The delivery was late, but the product quality is good.",
            "aspects": [
                {"term": "delivery", "polarity": "negative", "from": 4, "to": 12},
                {"term": "quality", "polarity": "positive", "from": 47, "to": 54}
            ]
        },
        {
            "id": "s6",
            "text": "The price is reasonable.",
            "aspects": [
                {"term": "price", "polarity": "positive", "from": 4, "to": 9}
            ]
        },
        {
            "id": "s7",
            "text": "The battery life is average.",
            "aspects": [
                {"term": "battery life", "polarity": "neutral", "from": 4, "to": 16}
            ]
        },
        {
            "id": "s8",
            "text": "Fast performance and quick boot time, but the fan is loud under heavy load.",
            "aspects": [
                {"term": "performance", "polarity": "positive", "from": 5, "to": 16},
                {"term": "boot time", "polarity": "positive", "from": 27, "to": 36},
                {"term": "fan", "polarity": "negative", "from": 46, "to": 49}
            ]
        },
        {
            "id": "s9",
            "text": "Customer service was helpful when my screen cracked.",
            "aspects": [
                {"term": "Customer service", "polarity": "positive", "from": 0, "to": 16},
                {"term": "screen", "polarity": "neutral", "from": 37, "to": 43}
            ]
        },
        {
            "id": "s10",
            "text": "Terrible sound quality from the built-in speakers and expensive price.",
            "aspects": [
                {"term": "sound quality", "polarity": "negative", "from": 9, "to": 22},
                {"term": "speakers", "polarity": "negative", "from": 41, "to": 49},
                {"term": "price", "polarity": "negative", "from": 64, "to": 69}
            ]
        }
    ]

    sample_json_path = config.SAMPLES_DATA_DIR / "sample_aspect_annotated.json"
    with open(sample_json_path, "w", encoding="utf-8") as f:
        json.dump(sample_annotated, f, indent=2)

    # Create CSV sample with 50 e-commerce reviews covering multiple products
    ecommerce_reviews = [
        {"product_name": "UltraBook Pro 15", "review_text": "The camera is excellent, but the battery drains quickly.", "rating": 3.5},
        {"product_name": "UltraBook Pro 15", "review_text": "The battery life is poor, but the display is amazing.", "rating": 3.0},
        {"product_name": "UltraBook Pro 15", "review_text": "The camera takes beautiful pictures, and the price is reasonable.", "rating": 4.5},
        {"product_name": "UltraBook Pro 15", "review_text": "The display is bright and beautiful with vibrant colors.", "rating": 5.0},
        {"product_name": "UltraBook Pro 15", "review_text": "The delivery was late, but the product quality is good.", "rating": 4.0},
        {"product_name": "UltraBook Pro 15", "review_text": "The price is reasonable for such a high quality laptop.", "rating": 4.5},
        {"product_name": "UltraBook Pro 15", "review_text": "The battery life is average, lasts around 5 hours of moderate use.", "rating": 3.0},
        {"product_name": "UltraBook Pro 15", "review_text": "Fast performance and quick boot time, highly recommended for developers.", "rating": 5.0},
        {"product_name": "UltraBook Pro 15", "review_text": "The fan noise is loud when running intense video editing software.", "rating": 3.0},
        {"product_name": "UltraBook Pro 15", "review_text": "Super sleek aluminum build quality, definitely keeping this laptop for work.", "rating": 5.0},
        {"product_name": "ZenPhone Ultra", "review_text": "Super crisp camera and incredible battery life lasting two full days.", "rating": 5.0},
        {"product_name": "ZenPhone Ultra", "review_text": "The screen is bright outdoors, but charging speed is somewhat slow.", "rating": 4.0},
        {"product_name": "ZenPhone Ultra", "review_text": "Way too expensive for the build quality. Plastic frame feels cheap.", "rating": 2.0},
        {"product_name": "ZenPhone Ultra", "review_text": "Amazing night mode pictures, the camera sensor is phenomenal.", "rating": 5.0},
        {"product_name": "ZenPhone Ultra", "review_text": "Customer service was unhelpful when I asked about warranty coverage.", "rating": 1.0},
        {"product_name": "ZenPhone Ultra", "review_text": "Smooth 120Hz display and flawless performance with no lag whatsoever.", "rating": 5.0},
        {"product_name": "ZenPhone Ultra", "review_text": "The speakers produce clear sound with great bass for a smartphone.", "rating": 4.5},
        {"product_name": "ZenPhone Ultra", "review_text": "Battery drains quickly while gaming and gets hot, so I decided to return it for a full refund.", "rating": 1.5},
        {"product_name": "AcousticPro Headphones", "review_text": "Deep bass and outstanding sound quality, perfect for studio monitoring.", "rating": 5.0},
        {"product_name": "AcousticPro Headphones", "review_text": "The ear cushions are comfortable, but the headband feels tight after two hours.", "rating": 3.5},
        {"product_name": "AcousticPro Headphones", "review_text": "Bluetooth connectivity drops constantly in crowded areas, sent it back to the seller.", "rating": 2.0},
        {"product_name": "AcousticPro Headphones", "review_text": "Fast shipping and secure packaging. Build quality is solid metal.", "rating": 4.5},
        {"product_name": "AcousticPro Headphones", "review_text": "The microphone is muffled during calls, but the audio playback is fantastic.", "rating": 3.5},
        {"product_name": "AcousticPro Headphones", "review_text": "Battery life lasts over 30 hours on a single charge. Super impressed!", "rating": 5.0},
        {"product_name": "AcousticPro Headphones", "review_text": "A bit heavy for jogging, but great price to performance ratio.", "rating": 4.0}
    ]

    sample_csv_path = config.SAMPLES_DATA_DIR / "sample_reviews.csv"
    pd.DataFrame(ecommerce_reviews).to_csv(sample_csv_path, index=False)

    return sample_json_path, sample_csv_path


# Ensure samples are created
create_sample_datasets()
