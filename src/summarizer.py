"""
Review Summarization Module (Model D).
Implements evidence-based extractive summarization grouped by aspect and sentiment.
Selects representative review quotes, computes review backing counts,
and avoids hallucinating unsupported features.
"""

from typing import List, Dict, Any, Optional
import re
from collections import defaultdict


class AspectSummarizer:
    """
    Extractive summarizer that aggregates aspect-level sentiment predictions
    into factual, evidence-backed summaries.
    """

    def __init__(self):
        pass

    def summarize(self, review_records: List[Dict[str, Any]], product_name: str = "This product") -> Dict[str, Any]:
        """
        Generates comprehensive multi-section summary:
        - Overall summary text
        - Positive highlights with review counts
        - Common complaints with review counts
        - Neutral observations
        - Aspect-wise detailed evidence and representative quotes
        - Buying insights
        """
        if not review_records:
            return {
                "overall_summary": "No reviews available to generate a summary.",
                "positive_highlights": [],
                "common_complaints": [],
                "neutral_observations": [],
                "aspect_breakdown": {},
                "total_reviews": 0,
                "total_aspects": 0
            }

        total_reviews = len(review_records)

        # Aggregate evidence by aspect category
        # category -> { 'positive': [quotes], 'negative': [quotes], 'neutral': [quotes], 'terms': set() }
        cat_data = defaultdict(lambda: {
            "positive_quotes": [],
            "negative_quotes": [],
            "neutral_quotes": [],
            "terms": set(),
            "total_mentions": 0
        })

        total_aspects_count = 0
        sentiment_totals = {"positive": 0, "negative": 0, "neutral": 0}

        for record in review_records:
            review_text = record.get("text", "")
            aspects = record.get("aspects", [])

            for asp in aspects:
                total_aspects_count += 1
                cat = asp.get("category", "General")
                term = asp.get("term", "")
                sentiment = asp.get("sentiment", "neutral").lower()
                sentence = asp.get("sentence", review_text).strip()

                cat_data[cat]["terms"].add(term)
                cat_data[cat]["total_mentions"] += 1
                sentiment_totals[sentiment] = sentiment_totals.get(sentiment, 0) + 1

                # Clean quote
                clean_quote = re.sub(r"\s+", " ", sentence)
                if sentiment == "positive":
                    cat_data[cat]["positive_quotes"].append(clean_quote)
                elif sentiment == "negative":
                    cat_data[cat]["negative_quotes"].append(clean_quote)
                else:
                    cat_data[cat]["neutral_quotes"].append(clean_quote)

        # Sort aspects by total frequency
        sorted_cats = sorted(cat_data.items(), key=lambda x: x[1]["total_mentions"], reverse=True)

        positive_highlights = []
        common_complaints = []
        neutral_observations = []
        aspect_breakdown = {}

        for cat, data in sorted_cats:
            pos_n = len(data["positive_quotes"])
            neg_n = len(data["negative_quotes"])
            neu_n = len(data["neutral_quotes"])
            total_cat = pos_n + neg_n + neu_n

            if total_cat == 0:
                continue

            pos_pct = round((pos_n / total_cat) * 100, 1)
            neg_pct = round((neg_n / total_cat) * 100, 1)

            # Pick best representative quote (concise, not too short or excessively long)
            rep_pos_quote = self._select_best_quote(data["positive_quotes"])
            rep_neg_quote = self._select_best_quote(data["negative_quotes"])
            rep_neu_quote = self._select_best_quote(data["neutral_quotes"])

            aspect_breakdown[cat] = {
                "total_mentions": total_cat,
                "positive_count": pos_n,
                "negative_count": neg_n,
                "neutral_count": neu_n,
                "positive_pct": pos_pct,
                "negative_pct": neg_pct,
                "terms": sorted(list(data["terms"])),
                "representative_positive": rep_pos_quote,
                "representative_negative": rep_neg_quote
            }

            if pos_pct >= 60 and pos_n >= 1:
                positive_highlights.append({
                    "category": cat,
                    "claim": f"{cat} is highly regarded ({pos_n} out of {total_cat} mentions positive, {pos_pct}%).",
                    "backing_count": pos_n,
                    "total_mentions": total_cat,
                    "percentage": pos_pct,
                    "representative_quote": rep_pos_quote
                })
            elif neg_pct >= 40 and neg_n >= 1:
                common_complaints.append({
                    "category": cat,
                    "claim": f"{cat} is a notable recurring complaint ({neg_n} out of {total_cat} mentions negative, {neg_pct}%).",
                    "backing_count": neg_n,
                    "total_mentions": total_cat,
                    "percentage": neg_pct,
                    "representative_quote": rep_neg_quote
                })
            elif neu_n >= 1:
                neutral_observations.append({
                    "category": cat,
                    "claim": f"{cat} receives mixed or average feedback ({neu_n} neutral / balanced mentions).",
                    "backing_count": neu_n,
                    "total_mentions": total_cat,
                    "representative_quote": rep_neu_quote or rep_pos_quote or rep_neg_quote
                })

        # Construct Overall Evidence-backed Narrative
        overall_summary = self._build_narrative(
            product_name=product_name,
            total_reviews=total_reviews,
            total_aspects=total_aspects_count,
            pos_highlights=positive_highlights,
            complaints=common_complaints,
            sentiment_totals=sentiment_totals
        )

        # Buying advice
        buying_advice = self._build_buying_advice(positive_highlights, common_complaints)

        return {
            "overall_summary": overall_summary,
            "positive_highlights": positive_highlights,
            "common_complaints": common_complaints,
            "neutral_observations": neutral_observations,
            "aspect_breakdown": aspect_breakdown,
            "buying_advice": buying_advice,
            "total_reviews": total_reviews,
            "total_aspects": total_aspects_count,
            "sentiment_totals": sentiment_totals
        }

    def _select_best_quote(self, quotes: List[str]) -> Optional[str]:
        if not quotes:
            return None
        # Deduplicate
        unique_quotes = list(dict.fromkeys(quotes))
        # Select quote with length closest to ideal range (30 - 120 chars)
        ideal_len = 65
        best = min(unique_quotes, key=lambda q: abs(len(q) - ideal_len))
        return best

    def _build_narrative(
        self,
        product_name: str,
        total_reviews: int,
        total_aspects: int,
        pos_highlights: List[Dict[str, Any]],
        complaints: List[Dict[str, Any]],
        sentiment_totals: Dict[str, int]
    ) -> str:
        parts = []
        pos_all = sentiment_totals.get("positive", 0)
        neg_all = sentiment_totals.get("negative", 0)
        total_sent = pos_all + neg_all + sentiment_totals.get("neutral", 0)
        overall_pos_pct = round((pos_all / max(1, total_sent)) * 100)

        parts.append(f"Analysis of {total_reviews} review{'s' if total_reviews != 1 else ''} for {product_name} reveals a total of {total_aspects} aspect mentions, with {overall_pos_pct}% positive sentiment overall.")

        top_pos = [p["category"] for p in pos_highlights[:3]]
        top_neg = [c["category"] for c in complaints[:3]]

        if top_pos and top_neg:
            pos_str = ", ".join(top_pos)
            neg_str = ", ".join(top_neg)
            parts.append(f"Customers appreciate the {pos_str}, while {neg_str} {'is a recurring complaint' if len(top_neg)==1 else 'are recurring complaints'}.")
        elif top_pos:
            pos_str = ", ".join(top_pos)
            parts.append(f"Customers consistently praise the {pos_str}.")
        elif top_neg:
            neg_str = ", ".join(top_neg)
            parts.append(f"Customer feedback is predominantly critical regarding {neg_str}.")
        else:
            parts.append("Customer opinions remain balanced across evaluated product characteristics.")

        return " ".join(parts)

    def _build_buying_advice(self, pos_highlights: List[Dict[str, Any]], complaints: List[Dict[str, Any]]) -> Dict[str, List[str]]:
        pros = [f"Recommended for buyers prioritizing {p['category']}." for p in pos_highlights[:3]]
        cons = [f"Caution advised if {c['category']} is critical to your use case." for c in complaints[:3]]

        return {
            "pros": pros if pros else ["Balanced performance across standard criteria."],
            "cons": cons if cons else ["No critical recurring deal-breakers identified."]
        }


# Global singleton instance
default_summarizer = AspectSummarizer()
