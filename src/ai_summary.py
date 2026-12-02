"""
AI Summary & Return Risk Assessment Module.
Generates comprehensive executive narratives, return risk diagnostics,
retention drivers, and buying advisories.
"""

from typing import List, Dict, Any, Optional
from collections import Counter


def generate_ai_summary(
    reviews_data: List[Dict[str, Any]],
    product_name: str = "This product",
    aspect_summary: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Produces an intelligent AI Executive Summary, Return Risk Analysis,
    and merchant/buyer advisory report.
    """
    total_reviews = len(reviews_data)
    if total_reviews == 0:
        return {
            "ai_narrative": "No review data available to generate an AI summary.",
            "return_rate": 0.0,
            "return_count": 0,
            "return_risk_level": "LOW RISK",
            "return_reasons": [],
            "retention_drivers": [],
            "buyer_verdict": "Insufficient data."
        }

    # 1. Tally return statistics
    returned_reviews = [r for r in reviews_data if r.get("return_status") in ("Returned", "Exchange/Replacement")]
    returned_count = len(returned_reviews)
    return_rate = round((returned_count / max(1, total_reviews)) * 100, 1)

    # Return reasons
    return_reasons_list = [r.get("return_reason") for r in returned_reviews if r.get("return_reason")]
    top_reasons = [
        {"reason": reason, "count": count}
        for reason, count in Counter(return_reasons_list).most_common(5)
    ]

    # 2. Return Risk Assessment
    if return_rate > 25.0:
        return_risk_level = "HIGH RETURN RISK"
        risk_color = "#e74c3c"
        risk_advice = f"High return frequency ({return_rate}%). Significant product defects or quality mismatches reported."
    elif return_rate >= 10.0:
        return_risk_level = "MODERATE RISK"
        risk_color = "#f39c12"
        risk_advice = f"Moderate return frequency ({return_rate}%). Certain recurring issues warrant careful buyer inspection."
    else:
        return_risk_level = "LOW RISK"
        risk_color = "#2ecc71"
        risk_advice = f"Low return frequency ({return_rate}%). Overwhelming majority of buyers retain the product."

    # 3. Retention Drivers & Praised Features
    retention_drivers = []
    aspect_breakdown = (aspect_summary or {}).get("aspect_breakdown", {})

    for cat, data in aspect_breakdown.items():
        if data.get("positive_pct", 0) >= 65 and data.get("positive_count", 0) >= 1:
            retention_drivers.append(f"{cat} ({data['positive_pct']}% Positive)")

    # 4. Generate AI Executive Narrative
    sentiment_totals = (aspect_summary or {}).get("sentiment_totals", {})
    pos_count = sentiment_totals.get("positive", 0)
    neg_count = sentiment_totals.get("negative", 0)
    total_aspects = max(1, pos_count + neg_count + sentiment_totals.get("neutral", 0))
    overall_pos_pct = round((pos_count / total_aspects) * 100)

    narrative_paragraphs = []

    # Paragraph 1: Executive Overview
    narrative_paragraphs.append(
        f"**Executive Synthesis for {product_name}:** Based on an in-depth AI analysis of {total_reviews} customer review{'s' if total_reviews != 1 else ''}, "
        f"the product holds an overall positive sentiment score of **{overall_pos_pct}%** across {total_aspects} analyzed aspect dimensions."
    )

    # Paragraph 2: Standout Strengths & Retention
    if retention_drivers:
        drivers_str = ", ".join(retention_drivers[:4])
        narrative_paragraphs.append(
            f"**Key Retention Drivers:** Customer satisfaction is primarily anchored by strong praise for **{drivers_str}**. "
            f"Buyers consistently note these characteristics as the decisive factors for keeping and recommending the product."
        )
    else:
        narrative_paragraphs.append(
            "**Key Retention Drivers:** Customer evaluations reflect a balanced experience across standard functional metrics."
        )

    # Paragraph 3: Return Behavior & Vulnerabilities
    if returned_count > 0:
        primary_reason_str = top_reasons[0]["reason"] if top_reasons else "general dissatisfaction"
        narrative_paragraphs.append(
            f"**Return & Dissatisfaction Profile:** **{returned_count} of {total_reviews} reviews ({return_rate}%)** report returning the product or seeking a refund/exchange. "
            f"The primary driver behind product returns is **{primary_reason_str}**. "
            f"{risk_advice}"
        )
    else:
        narrative_paragraphs.append(
            f"**Return & Dissatisfaction Profile:** No product returns or refund requests were identified in the analyzed sample ({return_rate}% return rate), "
            f"indicating strong initial customer retention and satisfaction."
        )

    # Paragraph 4: Final AI Recommendation
    if return_rate <= 10.0 and overall_pos_pct >= 65:
        buyer_verdict = f"Recommended Buy. {product_name} demonstrates strong customer satisfaction with minimal return risk."
    elif return_rate > 25.0:
        buyer_verdict = f"Proceed with Caution. Check return policy before purchasing due to elevated return rates ({return_rate}%)."
    else:
        buyer_verdict = f"Conditional Buy. Favorable for users whose requirements align with key strengths ({', '.join(retention_drivers[:2]) if retention_drivers else 'standard features'})."

    return {
        "ai_narrative": "\n\n".join(narrative_paragraphs),
        "return_rate": return_rate,
        "return_count": returned_count,
        "total_reviews": total_reviews,
        "return_risk_level": return_risk_level,
        "risk_color": risk_color,
        "risk_advice": risk_advice,
        "return_reasons": top_reasons,
        "retention_drivers": retention_drivers,
        "buyer_verdict": buyer_verdict
    }
