"""
Page 4: Automatic Summarization.
Generates structured, evidence-backed extractive summaries:
- Overall narrative
- Positive highlights with review count backing
- Common customer complaints
- Neutral observations
- Aspect-wise detailed summaries
- Evidence-backed buying insights
"""

import streamlit as st
import pandas as pd
from pathlib import Path
import config
from src.database import get_all_products, SessionLocal, Product, Review, AspectPrediction
from src.summarizer import default_summarizer
from src.ai_summary import generate_ai_summary
from src.ui_components import apply_custom_styles, render_return_badge, render_sidebar_info

st.set_page_config(page_title="Summarization - ABSA", page_icon="📝", layout="wide")
apply_custom_styles()
render_sidebar_info()

st.markdown('<div class="main-header">📝 Evidence-Based Review Summarization</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Extractive, hallucination-free summaries strictly backed by customer review evidence</div>', unsafe_allow_html=True)

products = get_all_products()
if not products:
    st.info("No products currently in the database. Please run analysis on Page 2 first.")
else:
    product_names = [p["name"] for p in products]
    selected_product_name = st.selectbox("Select Product to Summarize:", product_names)

    # Fetch reviews and predictions for this product
    session = SessionLocal()
    try:
        product_obj = session.query(Product).filter(Product.name == selected_product_name).first()
        if product_obj:
            reviews_data = []
            for r in product_obj.reviews:
                aspects_list = []
                for p in r.predictions:
                    aspects_list.append({
                        "term": p.aspect_term,
                        "category": p.aspect_category,
                        "sentiment": p.sentiment,
                        "confidence": p.confidence,
                        "sentence": p.supporting_sentence or r.review_text
                    })
                reviews_data.append({
                    "id": str(r.id),
                    "text": r.review_text,
                    "rating": r.rating,
                    "return_status": getattr(r, "return_status", "Not Returned") or "Not Returned",
                    "return_reason": getattr(r, "return_reason", None),
                    "aspects": aspects_list
                })
        else:
            reviews_data = []
    finally:
        session.close()

    if not reviews_data:
        st.warning(f"No reviews found for product '{selected_product_name}'.")
    else:
        # Run summarizers
        summary_result = default_summarizer.summarize(reviews_data, product_name=selected_product_name)
        ai_summary = generate_ai_summary(reviews_data, product_name=selected_product_name, aspect_summary=summary_result)

        # AI Summary & Return Status Card
        st.markdown(f"### 🤖 AI Executive Summary & Return Risk Diagnostic")
        
        sm1, sm2, sm3, sm4 = st.columns(4)
        with sm1:
            st.metric("Analyzed Reviews", ai_summary["total_reviews"])
        with sm2:
            st.metric("Product Returns", f"{ai_summary['return_count']} ({ai_summary['return_rate']}%)")
        with sm3:
            st.metric("Return Risk Level", ai_summary["return_risk_level"])
        with sm4:
            st.metric("Retention Rate", f"{round(100 - ai_summary['return_rate'], 1)}%")

        st.markdown(f"""
        <div style="background-color:#f8fafc; border-left:4px solid #3b82f6; padding:18px; border-radius:8px; margin-bottom:16px;">
            <div style="font-size:1.05rem; line-height:1.65; color:#1e293b;">
                {ai_summary['ai_narrative'].replace(chr(10)+chr(10), '<br/><br/>')}
            </div>
            <div style="margin-top:14px; padding-top:10px; border-top:1px solid #e2e8f0; font-weight:600; color:{ai_summary['risk_color']};">
                🎯 <strong>AI Buying Verdict:</strong> {ai_summary['buyer_verdict']}
            </div>
        </div>
        """, unsafe_allow_html=True)

        if ai_summary["return_reasons"]:
            st.markdown("#### 🔄 Primary Drivers Behind Product Returns")
            reasons_cols = st.columns(min(len(ai_summary["return_reasons"]), 3))
            for idx, r_info in enumerate(ai_summary["return_reasons"]):
                with reasons_cols[idx % len(reasons_cols)]:
                    st.markdown(f"""
                    <div class="metric-card" style="border-left:3px solid #ef4444; text-align:left;">
                        <div style="font-weight:600; color:#b91c1c;">{r_info['reason']}</div>
                        <div style="font-size:0.85rem; color:#64748b;">Reported in {r_info['count']} return cases</div>
                    </div>
                    """, unsafe_allow_html=True)

        st.markdown("---")

        # Overview Header Card
        st.markdown(f"### 📋 Extractive Highlights for {selected_product_name}")
        st.info(summary_result["overall_summary"])

        col_pos, col_neg = st.columns(2)

        with col_pos:
            st.markdown("### 🌟 Positive Highlights")
            pos_highlights = summary_result.get("positive_highlights", [])
            if pos_highlights:
                for h in pos_highlights:
                    st.markdown(f"""
                    <div style="background-color:#f0fdf4; border-left:4px solid #22c55e; padding:12px; margin-bottom:10px; border-radius:6px;">
                        <strong>{h['category']}</strong>: {h['claim']}<br/>
                        <span style="font-size:0.85rem; color:#15803d;">Supported by {h['backing_count']} of {h['total_mentions']} reviews ({h['percentage']}%)</span>
                        <div class="quote-box">"{h['representative_quote']}"</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.write("No dominant positive aspects identified.")

        with col_neg:
            st.markdown("### ⚠️ Common Complaints & Deal-Breakers")
            complaints = summary_result.get("common_complaints", [])
            if complaints:
                for c in complaints:
                    st.markdown(f"""
                    <div style="background-color:#fef2f2; border-left:4px solid #ef4444; padding:12px; margin-bottom:10px; border-radius:6px;">
                        <strong>{c['category']}</strong>: {c['claim']}<br/>
                        <span style="font-size:0.85rem; color:#b91c1c;">Reported in {c['backing_count']} of {c['total_mentions']} reviews ({c['percentage']}%)</span>
                        <div class="quote-box">"{c['representative_quote']}"</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.write("No major recurring complaints detected.")

        st.markdown("---")

        # Buying Advice
        st.subheader("💡 Evidence-Backed Buying Insights")
        b_advice = summary_result.get("buying_advice", {})
        adv_col1, adv_col2 = st.columns(2)

        with adv_col1:
            st.markdown("**Reasons to Buy (Key Strengths):**")
            for pro in b_advice.get("pros", []):
                st.markdown(f"✅ {pro}")

        with adv_col2:
            st.markdown("**Points of Caution (Potential Weaknesses):**")
            for con in b_advice.get("cons", []):
                st.markdown(f"⚠️ {con}")

        st.markdown("---")

        # Detailed Aspect Breakdown
        st.subheader("📊 Aspect-Wise Detailed Evidence Breakdown")
        breakdown = summary_result.get("aspect_breakdown", {})
        if breakdown:
            for cat, data in breakdown.items():
                with st.expander(f"📌 {cat} — {data['total_mentions']} mentions ({data['positive_count']} Pos, {data['negative_count']} Neg, {data['neutral_count']} Neu)"):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown(f"**Positive Quote:** {data.get('representative_positive') or 'None'}")
                    with c2:
                        st.markdown(f"**Negative Quote:** {data.get('representative_negative') or 'None'}")
                    st.caption(f"Associated terms: {', '.join(data.get('terms', []))}")
