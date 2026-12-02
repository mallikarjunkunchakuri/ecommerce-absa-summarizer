"""
Page 2: Review Analysis.
Allows single review, multi-line reviews, or CSV file input.
Performs fine-grained aspect extraction and polarity classification.
Persists findings to SQLite and updates dashboard metrics.
"""

import streamlit as st
import pandas as pd
from pathlib import Path
import config
from src.database import get_all_products, save_analysis_session
from src.analytics import analyze_reviews_batch
from src.data_loader import parse_csv_reviews
from src.ui_components import apply_custom_styles, render_sentiment_badge, render_return_badge, render_sidebar_info

st.set_page_config(page_title="Review Analysis - ABSA", page_icon="🔍", layout="wide")
apply_custom_styles()
render_sidebar_info()

st.markdown('<div class="main-header">🔍 Aspect-Based Review Analysis</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Analyze product reviews, extract fine-grained aspects, and determine localized sentiment</div>', unsafe_allow_html=True)

# Product Name selection or input
existing_products = [p["name"] for p in get_all_products()]
col_p1, col_p2 = st.columns([1, 1])

with col_p1:
    product_selection_mode = st.radio("Product selection method:", ["Enter New Product Name", "Select Existing Product"], horizontal=True)

with col_p2:
    if product_selection_mode == "Select Existing Product" and existing_products:
        product_name = st.selectbox("Select Product:", existing_products)
    else:
        product_name = st.text_input("Product Name:", value="SmartTech Laptop X1")

st.markdown("---")

input_tab1, input_tab2, input_tab3 = st.tabs(["Single Review", "Multiple Reviews (Batch)", "CSV File Upload"])

reviews_to_analyze = []

with input_tab1:
    single_text = st.text_area(
        "Enter a customer review:",
        value="The camera is excellent, but the battery drains quickly.",
        height=100
    )
    single_rating = st.slider("Rating (Optional):", min_value=1.0, max_value=5.0, value=4.0, step=0.5)

    if st.button("Analyze Single Review", type="primary", key="btn_single"):
        if single_text.strip():
            reviews_to_analyze = [{
                "text": single_text.strip(),
                "rating": single_rating,
                "source": "manual_single"
            }]

with input_tab2:
    multi_text = st.text_area(
        "Enter multiple reviews (one review per line):",
        value="The camera is excellent, but the battery drains quickly.\nThe battery life is poor, but the display is amazing.\nThe camera takes beautiful pictures, and the price is reasonable.\nThe delivery was late, but the product quality is good.",
        height=160
    )
    if st.button("Analyze Multi-Line Reviews", type="primary", key="btn_multi"):
        lines = [line.strip() for line in multi_text.strip().split("\n") if line.strip()]
        if lines:
            reviews_to_analyze = [{"text": l, "source": "manual_batch"} for l in lines]

with input_tab3:
    uploaded_file = st.file_uploader("Upload CSV containing reviews", type=["csv"])
    if uploaded_file is not None:
        try:
            df_upload = pd.read_csv(uploaded_file)
            st.write("Preview of uploaded data:")
            st.dataframe(df_upload.head(3), use_container_width=True)

            text_col = st.selectbox("Select review text column:", list(df_upload.columns))
            rating_candidates = ["None"] + list(df_upload.columns)
            rating_col = st.selectbox("Select star rating column (Optional):", rating_candidates)

            if st.button("Analyze Uploaded CSV", type="primary", key="btn_csv"):
                for _, row in df_upload.iterrows():
                    val = row[text_col]
                    if pd.notna(val) and str(val).strip():
                        r_score = float(row[rating_col]) if rating_col != "None" and pd.notna(row[rating_col]) else None
                        reviews_to_analyze.append({
                            "text": str(val).strip(),
                            "rating": r_score,
                            "source": "csv_upload"
                        })
        except Exception as e:
            st.error(f"Error reading CSV: {e}")

# Process and Display Analysis
if reviews_to_analyze:
    with st.spinner(f"Analyzing {len(reviews_to_analyze)} reviews for '{product_name}'..."):
        results = analyze_reviews_batch(reviews_to_analyze, product_name=product_name)

    # Save to SQLite database
    hist_id = save_analysis_session(
        product_name=product_name,
        reviews_data=results["processed_records"],
        summary_text=results["summary"]["overall_summary"]
    )

    st.success(f"Analysis complete for **{product_name}**! Saved record #{hist_id} to database.")

    # Results metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric("Reviews Processed", results["total_reviews"])
    with m2:
        st.metric("Aspect Mentions", results["total_aspects"])
    with m3:
        st.metric("Positive Mentions", results["summary"]["sentiment_totals"]["positive"])
    with m4:
        st.metric("Product Returns", f"{results['returned_count']} ({results['return_rate']}%)")
    with m5:
        st.metric("Return Risk Level", results["ai_summary"]["return_risk_level"])

    st.markdown("### 📝 Extracted Aspects and Localized Sentiments")
    aspects_df = results["aspects_df"]

    if not aspects_df.empty:
        # Display formatted table
        display_df = aspects_df[["review_text", "aspect_term", "category", "sentiment", "confidence", "supporting_sentence"]].copy()
        display_df.columns = ["Original Review", "Extracted Aspect", "Category", "Sentiment", "Confidence", "Supporting Clause"]
        st.dataframe(display_df, use_container_width=True)

        # Product Return Status Section
        st.markdown("### 🔄 Product Return Status Breakdown")
        return_cols = st.columns(min(len(results["processed_records"]), 3))
        for idx, rec in enumerate(results["processed_records"]):
            with return_cols[idx % len(return_cols)]:
                status = rec.get("return_status", "Not Returned")
                reason = rec.get("return_reason")
                st.markdown(f"""
                <div class="metric-card" style="margin-bottom:12px; text-align:left;">
                    <div style="font-weight:600; font-size:0.9rem; margin-bottom:6px;">Review #{rec['id']}</div>
                    <div style="font-style:italic; font-size:0.85rem; color:#475569; margin-bottom:8px;">"{rec['text'][:80]}..."</div>
                    <div>{render_return_badge(status)}</div>
                    {f'<div style="font-size:0.8rem; color:#b91c1c; margin-top:4px;"><strong>Reason:</strong> {reason}</div>' if reason else ''}
                </div>
                """, unsafe_allow_html=True)

        st.markdown("### 🔍 Different Sentiments for Different Aspects in Same Review")
        # Find reviews with multiple aspects and contrasting sentiments
        contrasting_found = False
        for rec in results["processed_records"]:
            aspects = rec["aspects"]
            if len(aspects) > 1:
                sents = {a["sentiment"] for a in aspects}
                if len(sents) > 1:
                    contrasting_found = True
                    st.markdown(f"**Review:** *\"{rec['text']}\"*")
                    sub_cols = st.columns(len(aspects))
                    for idx, a in enumerate(aspects):
                        with sub_cols[idx]:
                            st.markdown(f"""
                            <div class="metric-card">
                                <strong>{a['term'].title()}</strong><br/>
                                <small>Category: {a['category']}</small><br/>
                                {render_sentiment_badge(a['sentiment'])}<br/>
                                <small style="color:#64748b;">Conf: {a['confidence']:.2f}</small>
                            </div>
                            """, unsafe_allow_html=True)
                    st.markdown("<br/>", unsafe_allow_html=True)

        if not contrasting_found:
            st.info("No contrasting aspect polarities detected in single review sentences in this batch.")

        st.markdown("### 🤖 AI Executive Summary & Return Risk Diagnostic")
        st.markdown(f"""
        <div style="background-color:#f8fafc; border-left:4px solid #3b82f6; padding:16px; border-radius:8px; margin-bottom:16px;">
            <div style="font-size:1.05rem; line-height:1.6; color:#1e293b;">
                {results['ai_summary']['ai_narrative'].replace(chr(10)+chr(10), '<br/><br/>')}
            </div>
            <div style="margin-top:12px; padding-top:8px; border-top:1px solid #e2e8f0; font-weight:600; color:{results['ai_summary']['risk_color']};">
                🎯 <strong>AI Verdict:</strong> {results['ai_summary']['buyer_verdict']}
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.warning("No aspects were identified in the submitted reviews.")
