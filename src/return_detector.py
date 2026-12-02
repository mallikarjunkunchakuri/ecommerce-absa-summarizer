"""
Product Return Status and Intent Detector Module.
Uses NLP pattern matching, syntactic clause detection, and aspect correlation
to determine whether a customer review indicates the product was returned,
refunded, replaced, or kept.
"""

from typing import List, Dict, Any, Optional, Tuple
import re
from src.preprocessing import clean_text

# High-confidence indicators that a product was returned or a refund was requested
RETURNED_PATTERNS = [
    r"\b(?:i\s+)?returned\s+(?:it|this|them|the\s+\w+)\b",
    r"\b(?:i\s+)?sent\s+(?:it|this|them)\s+back\b",
    r"\b(?:i\s+)?am\s+returning\s+(?:it|this|them)\b",
    r"\b(?:i\s+)?will\s+(?:be\s+)?returning\s+(?:it|this|them)\b",
    r"\b(?:had|have)\s+to\s+return\s+(?:it|this|them)\b",
    r"\bdecided\s+to\s+return\s+(?:it|this|them)\b",
    r"\b(?:requested|asked\s+for|got|received?|demanded|want|issued?)\s+(?:a\s+)?(?:full\s+|partial\s+)?refund\b",
    r"\bshipped\s+(?:it|this|them)\s+back\b",
    r"\bgoing\s+back\s+to\s+(?:amazon|the\s+store|seller)\b",
    r"\bsending\s+(?:it|this|them)\s+back\b",
    r"\binitiated\s+(?:a\s+)?return\b",
    r"\breturn(?:ed)?\s+for\s+(?:a\s+)?refund\b",
    r"\bnot\s+worth\s+keeping\b",
    r"\bcouldn't\s+keep\s+(?:it|this)\b",
    r"\bthrew\s+(?:it|this)\s+(?:in|into)\s+the\s+trash\b"
]

# Indicators of product exchange or replacement
EXCHANGE_PATTERNS = [
    r"\basked\s+for\s+(?:a\s+)?(?:replacement|exchange)\b",
    r"\brequested\s+(?:a\s+)?(?:replacement|exchange)\b",
    r"\bexchanged\s+(?:it|this|them)\s+for\b",
    r"\bsent\s+(?:a\s+)?replacement\b",
    r"\bgot\s+(?:a\s+)?replacement\b",
    r"\breplacement\s+(?:arrived|was\s+sent)\b"
]

# Indicators that the customer explicitly kept the product
KEPT_PATTERNS = [
    r"\bdecided\s+to\s+keep\s+(?:it|this|them)\b",
    r"\bdefinitely\s+keeping\s+(?:it|this|them)\b",
    r"\bworth\s+keeping\b",
    r"\bkeeping\s+(?:it|this|them)\b",
    r"\bglad\s+i\s+(?:bought|kept)\s+(?:it|this)\b",
    r"\bwill\s+not\s+return\b",
    r"\bnever\s+returning\s+(?:this|it)\b"
]


def detect_return_status(
    review_text: str,
    aspects: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
    """
    Analyzes review text to determine whether the product was returned or not.
    
    Returns:
    {
        "return_status": "Returned" | "Exchange/Replacement" | "Kept" | "Not Returned",
        "is_returned": bool,
        "return_reason": Optional[str],
        "confidence": float,
        "supporting_sentence": Optional[str]
    }
    """
    cleaned = clean_text(review_text)
    if not cleaned:
        return {
            "return_status": "Not Returned",
            "is_returned": False,
            "return_reason": None,
            "confidence": 1.0,
            "supporting_sentence": None
        }

    lower_text = cleaned.lower()
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)

    # 1. Check for explicit "Returned" patterns
    for pattern in RETURNED_PATTERNS:
        match = re.search(pattern, lower_text)
        if match:
            # Find the sentence containing the match
            matched_sent = None
            for s in sentences:
                if re.search(pattern, s.lower()):
                    matched_sent = s.strip()
                    break

            reason = _infer_return_reason(lower_text, aspects)
            return {
                "return_status": "Returned",
                "is_returned": True,
                "return_reason": reason,
                "confidence": 0.95,
                "supporting_sentence": matched_sent or cleaned
            }

    # 2. Check for "Exchange / Replacement" patterns
    for pattern in EXCHANGE_PATTERNS:
        match = re.search(pattern, lower_text)
        if match:
            matched_sent = None
            for s in sentences:
                if re.search(pattern, s.lower()):
                    matched_sent = s.strip()
                    break

            reason = _infer_return_reason(lower_text, aspects)
            return {
                "return_status": "Exchange/Replacement",
                "is_returned": True,
                "return_reason": reason,
                "confidence": 0.90,
                "supporting_sentence": matched_sent or cleaned
            }

    # 3. Check for explicit "Kept" patterns
    for pattern in KEPT_PATTERNS:
        if re.search(pattern, lower_text):
            matched_sent = None
            for s in sentences:
                if re.search(pattern, s.lower()):
                    matched_sent = s.strip()
                    break

            return {
                "return_status": "Kept",
                "is_returned": False,
                "return_reason": None,
                "confidence": 0.92,
                "supporting_sentence": matched_sent or cleaned
            }

    # 4. Fallback: Not returned
    return {
        "return_status": "Not Returned",
        "is_returned": False,
        "return_reason": None,
        "confidence": 0.85,
        "supporting_sentence": None
    }


def _infer_return_reason(
    lower_text: str,
    aspects: Optional[List[Dict[str, Any]]] = None
) -> Optional[str]:
    """
    Identifies the primary product defect or complaint driving the return.
    """
    # First priority: Look for negative aspects detected in the review
    if aspects:
        negative_aspects = [
            a.get("term") or a.get("category")
            for a in aspects
            if a.get("sentiment", "").lower() == "negative"
        ]
        if negative_aspects:
            # Return top 2 negative aspects
            unique_neg = list(dict.fromkeys(negative_aspects))
            return f"Defect/Dissatisfaction in {', '.join(unique_neg[:2])}"

    # Second priority: Common keyword heuristics
    if "battery" in lower_text or "drain" in lower_text or "charge" in lower_text:
        return "Battery / Power issue"
    elif "screen" in lower_text or "display" in lower_text or "dead pixel" in lower_text or "cracked" in lower_text:
        return "Display / Screen defect"
    elif "sound" in lower_text or "audio" in lower_text or "speaker" in lower_text or "mic" in lower_text:
        return "Audio / Sound quality issue"
    elif "broken" in lower_text or "defect" in lower_text or "damage" in lower_text:
        return "Physical damage or defect on arrival"
    elif "late" in lower_text or "shipping" in lower_text or "delivery" in lower_text:
        return "Shipping delay or delivery problem"
    elif "slow" in lower_text or "freeze" in lower_text or "lag" in lower_text:
        return "Performance / Speed bottleneck"
    elif "fake" in lower_text or "counterfeit" in lower_text:
        return "Authenticity concern"

    return "Unspecified customer dissatisfaction"
