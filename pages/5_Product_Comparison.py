"""
Page 5: Multi-Product Comparison.
Compares two or more products side-by-side across dimensions (Camera, Battery, Display, Price, etc.).
Warns when sample size is too low for statistical confidence.
"""

import streamlit as st
import pandas as pd
from pathlib import Path
import config
from src.database import get_all_products, SessionLocal, Product
from src.analytics import compare_products_analytics, create_aspect_comparison_chart
from src.ui_components import apply_custom_styles, render_sidebar_info

st.set_page_config(page_title="Product Comparison - ABSA", page_icon="⚖️", layout="wide")
apply_custom_styles()
render_sidebar_info()

st.markdown('<div class="main-header">⚖️ Multi-Product Aspect Comparison</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Compare customer perception and net sentiment across competing products</div>', unsafe_allow_html=True)

products = get_all_products()
if len(products) < 2:
    st.warning("At least two products are required in the database to perform comparison. Please analyze reviews for another product on Page 2.")
else:
    product_options = [p["name"] for p in products]
    default_selected = product_options[:2] if len(product_options) >= 2 else product_options

    selected_prods = st.multiselect(
        "Select products to compare:",
        options=product_options,
        default=default_selected
    )

    if len(selected_prods) < 2:
        st.info("Please select at least two products above to visualize comparison.")
    else:
        # Load review records for selected products
        session = SessionLocal()
        product_records_map = {}
        try:
            for p_name in selected_prods:
                p_obj = session.query(Product).filter(Product.name == p_name).first()
                if p_obj:
                    p_reviews = []
                    for r in p_obj.reviews:
                        aspects_list = []
                        for p in r.predictions:
                            aspects_list.append({
                                "term": p.aspect_term,
                                "category": p.aspect_category,
                                "sentiment": p.sentiment,
                                "confidence": p.confidence
                            })
                        p_reviews.append({
                            "id": str(r.id),
                            "text": r.review_text,
                            "rating": r.rating,
                            "aspects": aspects_list
                        })
                    product_records_map[p_name] = p_reviews
        finally:
            session.close()

        comp_results = compare_products_analytics(product_records_map)
        comp_df = comp_results["comparison_df"]
        warnings = comp_results["warnings"]

        # Display reliability warnings
        for w in warnings:
            st.warning(f"⚠️ **Sample Size Caution:** {w}")

        if not comp_df.empty:
            st.markdown("### 📊 Net Aspect Sentiment Comparison")
            st.caption("Net Sentiment Score ranges from -100 (100% negative mentions) to +100 (100% positive mentions).")
            fig_comp = create_aspect_comparison_chart(comp_df)
            st.plotly_chart(fig_comp, use_container_width=True)

            st.markdown("---")

            st.markdown("### 📋 Side-by-Side Aspect Metrics Table")
            display_comp_df = comp_df[["Product", "Category", "Total Mentions", "Positive", "Negative", "Neutral", "Positive %", "Net Sentiment Score"]]
            st.dataframe(display_comp_df, use_container_width=True, hide_index=True)

            st.markdown("---")

            # High-level Winner Assessment
            st.subheader("🏆 Category Leadership Summary")
            categories = comp_df["Category"].unique()
            cols = st.columns(min(len(categories), 3))

            for idx, cat in enumerate(categories):
                cat_sub = comp_df[comp_df["Category"] == cat]
                best_row = cat_sub.loc[cat_sub["Net Sentiment Score"].idxmax()]
                with cols[idx % len(cols)]:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div style="font-weight:700; font-size:1.05rem;">{cat}</div>
                        <div style="color:#15803d; font-size:1.15rem; font-weight:700;">Leader: {best_row['Product']}</div>
                        <div style="font-size:0.85rem; color:#64748b;">Net Score: {best_row['Net Sentiment Score']} ({best_row['Positive %']}% Pos)</div>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("No common aspect predictions found for the selected products.")
