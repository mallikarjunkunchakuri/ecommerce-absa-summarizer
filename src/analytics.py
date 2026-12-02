"""
Analytics engine and visualization module.
Orchestrates end-to-end review processing, aspect aggregation,
multi-product comparison, and Plotly visualization generation.
"""

from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import config
from src.preprocessing import clean_text
from src.aspect_extractor import default_aspect_extractor
from src.sentiment_classifier import default_sentiment_classifier
from src.aspect_mapper import default_aspect_mapper
from src.summarizer import default_summarizer
from src.return_detector import detect_return_status
from src.ai_summary import generate_ai_summary


def analyze_reviews_batch(
    reviews: List[Dict[str, Any]],
    product_name: str = "Product"
) -> Dict[str, Any]:
    """
    End-to-end pipeline:
    1. Preprocesses review texts.
    2. Extracts fine-grained aspect terms.
    3. Maps terms to canonical categories.
    4. Predicts aspect-level sentiment and confidence.
    5. Detects product return status and return reason.
    6. Summarizes evidence and compiles AI summary reports.
    """
    processed_records = []

    for item in reviews:
        raw_text = item.get("text") or item.get("review_text") or ""
        cleaned = clean_text(raw_text)
        if not cleaned:
            continue

        rating = item.get("rating")
        review_id = item.get("id", str(len(processed_records) + 1))

        # 1. Aspect extraction
        extracted_aspects = default_aspect_extractor.extract_aspects(cleaned)

        aspect_predictions = []
        for asp in extracted_aspects:
            term = asp["term"]
            category = default_aspect_mapper.map_aspect(term)

            # 2. Aspect sentiment prediction
            sent_result = default_sentiment_classifier.predict(cleaned, term)

            aspect_predictions.append({
                "term": term,
                "category": category,
                "sentiment": sent_result["sentiment"],
                "confidence": sent_result["confidence"],
                "probabilities": sent_result["probabilities"],
                "sentence": sent_result.get("supporting_context", cleaned),
                "start_char": asp.get("start_char"),
                "end_char": asp.get("end_char")
            })

        # 3. Product return detection
        ret_info = detect_return_status(cleaned, aspect_predictions)

        processed_records.append({
            "id": review_id,
            "text": cleaned,
            "rating": rating,
            "aspects": aspect_predictions,
            "return_status": ret_info["return_status"],
            "is_returned": ret_info["is_returned"],
            "return_reason": ret_info["return_reason"],
            "return_confidence": ret_info["confidence"],
            "source": item.get("source", "manual")
        })

    # 4. Extractive Summarization
    summary = default_summarizer.summarize(processed_records, product_name=product_name)

    # 5. AI Summary & Return Diagnostics
    ai_summary = generate_ai_summary(processed_records, product_name=product_name, aspect_summary=summary)

    # 6. Aspect-level tabular metrics
    aspect_rows = []
    for r in processed_records:
        for asp in r["aspects"]:
            aspect_rows.append({
                "review_id": r["id"],
                "review_text": r["text"],
                "rating": r["rating"],
                "return_status": r["return_status"],
                "return_reason": r["return_reason"],
                "aspect_term": asp["term"],
                "category": asp["category"],
                "sentiment": asp["sentiment"],
                "confidence": asp["confidence"],
                "supporting_sentence": asp["sentence"]
            })

    aspects_df = pd.DataFrame(aspect_rows)

    return {
        "processed_records": processed_records,
        "aspects_df": aspects_df,
        "summary": summary,
        "ai_summary": ai_summary,
        "total_reviews": len(processed_records),
        "total_aspects": len(aspect_rows),
        "returned_count": ai_summary["return_count"],
        "return_rate": ai_summary["return_rate"]
    }


def compare_products_analytics(
    product_records: Dict[str, List[Dict[str, Any]]]
) -> Dict[str, Any]:
    """
    Compares two or more products across aspect categories:
    - Calculates category sentiment breakdown
    - Net sentiment score: (Pos - Neg) / Total mentions
    - Reliability warnings for products with low review counts (< 5)
    """
    comparison_data = []
    warnings = []

    for p_name, reviews in product_records.items():
        if len(reviews) < 5:
            warnings.append(f"Product '{p_name}' has only {len(reviews)} reviews. Insights may be statistically limited.")

        cat_counts = {}
        for r in reviews:
            for asp in r.get("aspects", []):
                cat = asp.get("category", "General")
                sentiment = asp.get("sentiment", "neutral").lower()

                if cat not in cat_counts:
                    cat_counts[cat] = {"positive": 0, "negative": 0, "neutral": 0, "total": 0}

                cat_counts[cat][sentiment] += 1
                cat_counts[cat]["total"] += 1

        for cat, counts in cat_counts.items():
            total = counts["total"]
            net_score = round(((counts["positive"] - counts["negative"]) / max(1, total)) * 100, 1)
            pos_pct = round((counts["positive"] / max(1, total)) * 100, 1)

            comparison_data.append({
                "Product": p_name,
                "Category": cat,
                "Total Mentions": total,
                "Positive": counts["positive"],
                "Negative": counts["negative"],
                "Neutral": counts["neutral"],
                "Positive %": pos_pct,
                "Net Sentiment Score": net_score
            })

    comp_df = pd.DataFrame(comparison_data)

    return {
        "comparison_df": comp_df,
        "warnings": warnings
    }


# Visualization Generators using Plotly
def create_sentiment_pie_chart(sentiment_counts: Dict[str, int]) -> go.Figure:
    """Creates a donut chart for sentiment distribution."""
    labels = ["Positive", "Negative", "Neutral"]
    values = [
        sentiment_counts.get("positive", 0),
        sentiment_counts.get("negative", 0),
        sentiment_counts.get("neutral", 0)
    ]
    colors = [config.THEME_COLORS["positive"], config.THEME_COLORS["negative"], config.THEME_COLORS["neutral"]]

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.55,
        marker=dict(colors=colors),
        textinfo="label+percent",
        hoverinfo="label+value+percent"
    )])
    fig.update_layout(
        title="Overall Sentiment Distribution",
        margin=dict(t=40, b=20, l=20, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
    )
    return fig


def create_aspect_sentiment_bar_chart(aspect_breakdown: Dict[str, Dict[str, Any]]) -> go.Figure:
    """Creates a stacked horizontal bar chart showing positive, negative, and neutral per category."""
    categories = list(aspect_breakdown.keys())
    pos_counts = [aspect_breakdown[c]["positive_count"] for c in categories]
    neg_counts = [aspect_breakdown[c]["negative_count"] for c in categories]
    neu_counts = [aspect_breakdown[c]["neutral_count"] for c in categories]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=categories,
        x=pos_counts,
        name="Positive",
        orientation="h",
        marker=dict(color=config.THEME_COLORS["positive"])
    ))
    fig.add_trace(go.Bar(
        y=categories,
        x=neu_counts,
        name="Neutral",
        orientation="h",
        marker=dict(color=config.THEME_COLORS["neutral"])
    ))
    fig.add_trace(go.Bar(
        y=categories,
        x=neg_counts,
        name="Negative",
        orientation="h",
        marker=dict(color=config.THEME_COLORS["negative"])
    ))

    fig.update_layout(
        barmode="stack",
        title="Aspect Category Sentiment Counts",
        xaxis_title="Number of Mentions",
        yaxis=dict(autorange="reversed"),
        margin=dict(t=40, b=30, l=40, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def create_aspect_comparison_chart(comparison_df: pd.DataFrame) -> go.Figure:
    """Creates grouped bar chart comparing products across categories."""
    if comparison_df.empty:
        return go.Figure()

    fig = px.bar(
        comparison_df,
        x="Category",
        y="Net Sentiment Score",
        color="Product",
        barmode="group",
        title="Net Sentiment Score by Aspect Category (Pos% - Neg%)",
        labels={"Net Sentiment Score": "Net Sentiment Score (-100 to +100)"},
        color_discrete_sequence=px.colors.qualitative.Plotly
    )
    fig.update_layout(
        yaxis=dict(range=[-105, 105]),
        margin=dict(t=40, b=40, l=40, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig
