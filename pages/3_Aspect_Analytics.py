"""
Page 3: Aspect Analytics.
Deep dive into aspect category distributions, frequencies, percentages,
and interactive Plotly visualizations.
"""

import streamlit as st
import pandas as pd
from pathlib import Path
import config
from src.database import get_all_products, SessionLocal, AspectPrediction, Review, Product
from src.analytics import create_sentiment_pie_chart, create_aspect_sentiment_bar_chart
from src.ui_components import apply_custom_styles, render_sidebar_info

st.set_page_config(page_title="Aspect Analytics - ABSA", page_icon="📈", layout="wide")
apply_custom_styles()
render_sidebar_info()

st.markdown('<div class="main-header">📈 Aspect-Level Analytics & Metrics</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Granular sentiment metrics and frequency breakdowns across product dimensions</div>', unsafe_allow_html=True)

# Select Product or view All Products
products = get_all_products()
product_names = ["All Products Combined"] + [p["name"] for p in products]
selected_product = st.selectbox("Select Target Product:", product_names)

session = SessionLocal()
try:
    query = session.query(
        AspectPrediction.aspect_category.label("category"),
        AspectPrediction.aspect_term,
        AspectPrediction.sentiment,
        AspectPrediction.confidence,
        Review.rating,
        Product.name.label("product_name")
    ).join(Review, AspectPrediction.review_id == Review.id).join(Product, Review.product_id == Product.id)

    if selected_product != "All Products Combined":
        query = query.filter(Product.name == selected_product)

    records = query.all()
finally:
    session.close()

if not records:
    st.warning("No aspect analysis data found for the selected product. Please analyze reviews on Page 2 first.")
else:
    df = pd.DataFrame(records)
    if "aspect_category" in df.columns and "category" not in df.columns:
        df["category"] = df["aspect_category"]

    # Average rating if available
    valid_ratings = df["rating"].dropna()
    avg_rating = round(valid_ratings.mean(), 2) if not valid_ratings.empty else None

    # Summary metric cards
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Total Aspect Mentions", len(df))
    with m2:
        st.metric("Unique Aspect Terms", df["aspect_term"].str.lower().nunique())
    with m3:
        st.metric("Aspect Categories", df["category"].nunique())
    with m4:
        st.metric("Average Star Rating", f"{avg_rating} / 5.0" if avg_rating else "N/A")

    st.markdown("---")

    # Category Breakdown Table
    st.subheader("Category Sentiment Metrics Table")
    cat_summary = []
    breakdown_dict = {}

    for cat in sorted(df["category"].unique()):
        cat_df = df[df["category"] == cat]
        total_m = len(cat_df)
        pos_m = len(cat_df[cat_df["sentiment"] == "positive"])
        neg_m = len(cat_df[cat_df["sentiment"] == "negative"])
        neu_m = len(cat_df[cat_df["sentiment"] == "neutral"])

        # Correct aspect-specific denominators
        pos_pct = round((pos_m / total_m) * 100, 1)
        neg_pct = round((neg_m / total_m) * 100, 1)
        neu_pct = round((neu_m / total_m) * 100, 1)

        cat_summary.append({
            "Aspect Category": cat,
            "Total Mentions": total_m,
            "Positive": pos_m,
            "Negative": neg_m,
            "Neutral": neu_m,
            "Positive %": f"{pos_pct}%",
            "Negative %": f"{neg_pct}%",
            "Neutral %": f"{neu_pct}%",
            "Unique Terms": cat_df["aspect_term"].str.lower().nunique()
        })

        breakdown_dict[cat] = {
            "positive_count": pos_m,
            "negative_count": neg_m,
            "neutral_count": neu_m,
            "total_mentions": total_m
        }

    df_cat_summary = pd.DataFrame(cat_summary)
    st.dataframe(df_cat_summary, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Interactive Visualizations
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        st.subheader("Category Sentiment Distribution")
        fig_bar = create_aspect_sentiment_bar_chart(breakdown_dict)
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_chart2:
        st.subheader("Overall Polarity Breakdown")
        sent_counts = {
            "positive": len(df[df["sentiment"] == "positive"]),
            "negative": len(df[df["sentiment"] == "negative"]),
            "neutral": len(df[df["sentiment"] == "neutral"])
        }
        fig_pie = create_sentiment_pie_chart(sent_counts)
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("---")

    # Aspect Terms Lexicon Frequency Chart
    st.subheader("Most Frequently Mentioned Aspect Terms")
    top_terms = df["aspect_term"].str.lower().value_counts().head(12).reset_index()
    top_terms.columns = ["Aspect Term", "Mentions"]

    import plotly.express as px
    fig_terms = px.bar(
        top_terms,
        x="Mentions",
        y="Aspect Term",
        orientation="h",
        color="Mentions",
        color_continuous_scale="Blues"
    )
    fig_terms.update_layout(yaxis=dict(autorange="reversed"), margin=dict(t=20, b=20, l=40, r=20))
    st.plotly_chart(fig_terms, use_container_width=True)
