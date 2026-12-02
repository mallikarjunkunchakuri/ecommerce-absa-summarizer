"""
Page 8: Analysis History.
Allows inspecting historical ABSA runs persisted in SQLite,
searching by product, inspecting aspect predictions, and deleting records.
"""

import streamlit as st
import pandas as pd
from pathlib import Path
import config
from src.database import get_all_history, delete_history_record, SessionLocal, AnalysisHistory, Product
from src.ui_components import apply_custom_styles, render_sidebar_info

st.set_page_config(page_title="Analysis History - ABSA", page_icon="📜", layout="wide")
apply_custom_styles()
render_sidebar_info()

st.markdown('<div class="main-header">📜 Persistent Analysis History</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Review, search, and audit past product review analysis sessions stored in SQLite</div>', unsafe_allow_html=True)

history_list = get_all_history()

if not history_list:
    st.info("No past analysis sessions recorded in database. Analyze reviews on Page 2 to populate history.")
else:
    # Filter / Search bar
    search_query = st.text_input("🔍 Filter by Product Name:", value="").strip().lower()

    filtered_history = [
        h for h in history_list
        if not search_query or search_query in h["product_name"].lower()
    ]

    st.write(f"Showing **{len(filtered_history)}** analysis sessions:")

    for item in filtered_history:
        with st.expander(f"📦 {item['product_name']} — {item['created_at']} ({item['review_count']} reviews, {item['aspects_count']} aspects)"):
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                st.metric("Total Reviews", item["review_count"])
            with c2:
                st.metric("Positive Aspects", item["positive_count"])
            with c3:
                st.metric("Negative Aspects", item["negative_count"])
            with c4:
                st.metric("Neutral Aspects", item["neutral_count"])
            with c5:
                st.metric("Returns", f"{item.get('returned_count', 0)} ({item.get('return_rate', 0.0)}%)")

            st.markdown("#### Generated Summary")
            st.info(item.get("summary_text") or "No narrative summary recorded.")

            # Option to inspect full reviews and delete
            col_inspect, col_del = st.columns([4, 1])

            with col_del:
                if st.button(f"🗑️ Delete #{item['id']}", key=f"del_{item['id']}"):
                    success = delete_history_record(item["id"])
                    if success:
                        st.success(f"Record #{item['id']} deleted.")
                        st.rerun()
                    else:
                        st.error("Failed to delete record.")
