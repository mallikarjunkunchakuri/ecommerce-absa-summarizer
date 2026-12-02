"""
Main Streamlit Application Entrypoint.
E-Commerce Aspect-Based Review Summarizer.
"""

import streamlit as st
import pandas as pd
from pathlib import Path
import config
from src.database import get_overall_stats, get_all_products
from src.analytics import analyze_reviews_batch
from src.ui_components import apply_custom_styles, render_sentiment_badge, render_sidebar_info

st.set_page_config(
    page_title="E-Commerce ABSA Summarizer",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_custom_styles()
render_sidebar_info()

st.markdown('<div class="main-header">🛍️ E-Commerce Aspect-Based Review Summarizer</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Fine-Grained Aspect Extraction, Sentiment Classification, and Evidence-Backed Summarization for Product Reviews</div>', unsafe_allow_html=True)

# Overview metrics from SQLite
stats = get_overall_stats()
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Total Products", stats["total_products"])
with col2:
    st.metric("Total Reviews", stats["total_reviews"])
with col3:
    st.metric("Aspect Mentions", stats["total_aspects"])
with col4:
    st.metric("Positive Aspects", stats["positive_count"])
with col5:
    st.metric("Negative Aspects", stats["negative_count"])

st.markdown("---")

tab_intro, tab_demo, tab_arch = st.tabs(["📌 Project Overview", "⚡ Instant Live Demo", "🏛️ System Architecture"])

with tab_intro:
    st.subheader("Academic Abstract & Core Objectives")
    st.markdown("""
    Modern e-commerce platforms host millions of unstructured customer reviews. While star ratings provide a coarse-grained score, they conceal critical nuance: a customer might award 4 stars while complaining about battery life, or give 2 stars to an excellent camera because shipping was delayed.

    **Aspect-Based Sentiment Analysis (ABSA)** decomposes review texts into individual product dimensions and predicts targeted sentiments for each aspect.
    This system implements:
    - **Model A (Aspect Extraction):** BIO token classification identifying product features and components.
    - **Model B (Aspect Sentiment):** Targeted sentiment classification evaluating polarity in the specific syntactic context of each aspect.
    - **Model C (Category Mapping):** Dynamic taxonomy mapping fine-grained terms (e.g. *retina display*, *charge speed*) to canonical e-commerce dimensions.
    - **Model D (Extractive Summarization):** Factual, evidence-based synthesis grouping positive highlights and common complaints backed by actual review counts.
    """)

    st.info("💡 **Navigation:** Use the sidebar on the left to navigate to all 8 specialized application pages.")

with tab_demo:
    st.subheader("Test Aspect-Based Review Analysis Instantly")
    st.caption("Enter one or more customer reviews to extract aspects and predict sentiments in real time.")

    sample_input = st.selectbox(
        "Choose an exemplary test case or write your own below:",
        [
            "The camera is excellent, but the battery is poor.",
            "The display is bright and beautiful, but the fan noise is unbearable.",
            "The delivery was late, but the product quality and price are good.",
            "Fast performance and quick boot time, however customer service was unhelpful."
        ]
    )

    user_text = st.text_area("Review Text:", value=sample_input, height=80)

    if st.button("🚀 Analyze Review Now", type="primary"):
        if not user_text.strip():
            st.error("Please provide review text.")
        else:
            with st.spinner("Extracting aspects and classifying polarity..."):
                res = analyze_reviews_batch([{"text": user_text}], product_name="Demo Item")
                aspects = res["processed_records"][0]["aspects"]

            if not aspects:
                st.warning("No product aspects detected in this text.")
            else:
                st.success(f"Detected **{len(aspects)}** aspect mentions:")

                cols = st.columns(min(len(aspects), 4))
                for idx, asp in enumerate(aspects):
                    with cols[idx % len(cols)]:
                        st.markdown(f"""
                        <div class="metric-card">
                            <div style="font-weight:700; font-size:1.1rem;">{asp['term'].title()}</div>
                            <div style="color:#64748b; font-size:0.85rem; margin-bottom:6px;">Category: {asp['category']}</div>
                            <div>{render_sentiment_badge(asp['sentiment'])}</div>
                            <div style="font-size:0.8rem; color:#94a3b8; margin-top:6px;">Conf: {asp['confidence']:.2f}</div>
                        </div>
                        """, unsafe_allow_html=True)

                st.markdown("#### Summary Insight")
                st.info(res["summary"]["overall_summary"])

with tab_arch:
    st.subheader("End-to-End System Pipeline")
    st.markdown("""
    ```
    Raw Customer Reviews (CSV / JSON / Text Area)
                         │
                         ▼
             Text Preprocessing & Clause Tokenization
                         │
        ┌────────────────┴────────────────┐
        ▼                                 ▼
    [Model A: Extractor]          [Model C: Taxonomy]
    BIO Sequence Tagger        Aspect Category Mapping
    (B-ASP, I-ASP, O)             (Battery, Camera, etc.)
        │                                 │
        └────────────────┬────────────────┘
                         ▼
             [Model B: Classifier]
      Targeted Aspect Sentiment Analysis
         (Positive / Negative / Neutral)
                         │
                         ▼
             [Model D: Summarizer]
       Evidence-Based Extractive Synthesis
     & Structured Plotly Visual Analytics
    ```
    """)
