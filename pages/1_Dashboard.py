"""
Page 1: System Dashboard.
Displays global metrics, sentiment distributions, top praised/complained aspects,
model operational status, and recent analysis history.
"""

import streamlit as st
import pandas as pd
from pathlib import Path
import config
from src.database import get_overall_stats, get_all_history, SessionLocal, AspectPrediction, Product
from src.analytics import create_sentiment_pie_chart, create_aspect_sentiment_bar_chart
from src.ui_components import apply_custom_styles, render_sidebar_info

st.set_page_config(page_title="Dashboard - ABSA", page_icon="📊", layout="wide")
apply_custom_styles()
render_sidebar_info()

st.markdown('<div class="main-header">📊 Executive ABSA Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Comprehensive overview of products, sentiment distributions, and aspect insights</div>', unsafe_allow_html=True)

stats = get_overall_stats()

# Key metrics
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Total Reviews Analyzed", f"{stats['total_reviews']:,}")
with col2:
    st.metric("Total Products", f"{stats['total_products']:,}")
with col3:
    st.metric("Aspect Mentions Extracted", f"{stats['total_aspects']:,}")
with col4:
    pos = stats["positive_count"]
    total = max(1, pos + stats["negative_count"] + stats["neutral_count"])
    st.metric("Positive Sentiment Rate", f"{round((pos / total) * 100, 1)}%")
with col5:
    ret_cnt = stats.get("returned_count", 0)
    ret_rate = stats.get("global_return_rate", 0.0)
    st.metric("Global Return Rate", f"{ret_rate}%", f"{ret_cnt} returns")

st.markdown("---")

# Query aspect rankings from DB
session = SessionLocal()
try:
    aspect_records = session.query(
        AspectPrediction.aspect_category,
        AspectPrediction.sentiment
    ).all()
finally:
    session.close()

if aspect_records:
    df_aspects = pd.DataFrame(aspect_records, columns=["category", "sentiment"])

    c1, c2 = st.columns([1, 1])

    with c1:
        st.subheader("Global Sentiment Distribution")
        sent_counts = {
            "positive": stats["positive_count"],
            "negative": stats["negative_count"],
            "neutral": stats["neutral_count"]
        }
        fig_pie = create_sentiment_pie_chart(sent_counts)
        st.plotly_chart(fig_pie, use_container_width=True)

    with c2:
        st.subheader("Aspect Category Breakdown")
        breakdown = {}
        for cat in df_aspects["category"].unique():
            cat_df = df_aspects[df_aspects["category"] == cat]
            breakdown[cat] = {
                "positive_count": len(cat_df[cat_df["sentiment"] == "positive"]),
                "negative_count": len(cat_df[cat_df["sentiment"] == "negative"]),
                "neutral_count": len(cat_df[cat_df["sentiment"] == "neutral"]),
                "total_mentions": len(cat_df)
            }
        # Sort by total mentions
        breakdown = dict(sorted(breakdown.items(), key=lambda x: x[1]["total_mentions"], reverse=True))
        fig_bar = create_aspect_sentiment_bar_chart(breakdown)
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("---")

    col_pos, col_neg = st.columns(2)
    with col_pos:
        st.subheader("🌟 Top Positively Praised Aspects")
        pos_df = df_aspects[df_aspects["sentiment"] == "positive"]["category"].value_counts().reset_index()
        pos_df.columns = ["Aspect Category", "Positive Mentions"]
        st.dataframe(pos_df.head(6), use_container_width=True, hide_index=True)

    with col_neg:
        st.subheader("⚠️ Top Customer Complaints")
        neg_df = df_aspects[df_aspects["sentiment"] == "negative"]["category"].value_counts().reset_index()
        neg_df.columns = ["Aspect Category", "Negative Mentions"]
        st.dataframe(neg_df.head(6), use_container_width=True, hide_index=True)

else:
    st.info("No aspect data recorded yet. Run analysis on Page 2 or seed sample data.")

st.markdown("---")

# Recent Analysis History
st.subheader("Recent Analysis History")
history_records = get_all_history()
if history_records:
    df_hist = pd.DataFrame(history_records)
    df_display = df_hist[["product_name", "review_count", "aspects_count", "positive_count", "negative_count", "neutral_count", "created_at"]]
    df_display.columns = ["Product", "Reviews", "Aspects", "Positive", "Negative", "Neutral", "Timestamp"]
    st.dataframe(df_display.head(10), use_container_width=True, hide_index=True)
else:
    st.write("No analysis history recorded yet.")
