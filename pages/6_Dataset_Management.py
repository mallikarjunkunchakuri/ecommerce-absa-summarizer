"""
Page 6: Dataset Management.
Allows uploading custom CSV/JSON datasets, inspecting schemas,
validating columns, viewing dataset statistics, and running preprocessing.
"""

import streamlit as st
import pandas as pd
import json
from pathlib import Path
import config
from src.data_loader import parse_csv_reviews
from src.preprocessing import clean_text
from src.ui_components import apply_custom_styles, render_sidebar_info

st.set_page_config(page_title="Dataset Management - ABSA", page_icon="📁", layout="wide")
apply_custom_styles()
render_sidebar_info()

st.markdown('<div class="main-header">📁 Dataset Management & Preprocessing</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Inspect raw corpora, upload custom review files, validate schemas, and run preprocessing pipelines</div>', unsafe_allow_html=True)

tab_upload, tab_system_data, tab_stats = st.tabs(["📤 Upload & Clean Custom Dataset", "📦 System Datasets", "📊 Preprocessing Reports"])

with tab_upload:
    st.subheader("Upload Custom Review Dataset (CSV or JSON)")
    uploaded_file = st.file_uploader("Upload CSV or JSON file", type=["csv", "json"])

    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith(".csv"):
                df_raw = pd.read_csv(uploaded_file)
            else:
                data_json = json.load(uploaded_file)
                df_raw = pd.DataFrame(data_json)

            st.write(f"Loaded **{len(df_raw)}** rows. Preview:")
            st.dataframe(df_raw.head(4), use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                text_col = st.selectbox("Select Review Text Column:", list(df_raw.columns))
            with col2:
                rating_options = ["None"] + list(df_raw.columns)
                rating_col = st.selectbox("Select Rating Column (Optional):", rating_options)

            if st.button("Run Preprocessing on Uploaded Data", type="primary"):
                with st.spinner("Cleaning records, removing duplicates, and validating schema..."):
                    cleaned_rows = []
                    invalid_count = 0
                    seen = set()

                    for _, row in df_raw.iterrows():
                        val = row[text_col]
                        if pd.isna(val) or not str(val).strip():
                            invalid_count += 1
                            continue

                        txt = clean_text(str(val))
                        norm = txt.lower()
                        if norm in seen:
                            continue
                        seen.add(norm)

                        rating_val = float(row[rating_col]) if rating_col != "None" and pd.notna(row[rating_col]) else None

                        cleaned_rows.append({
                            "text": txt,
                            "rating": rating_val
                        })

                    cleaned_df = pd.DataFrame(cleaned_rows)

                st.success(f"Processing complete: {len(cleaned_df)} valid deduplicated records retained ({invalid_count} empty/invalid removed).")
                st.dataframe(cleaned_df.head(5), use_container_width=True)

                # Download button for cleaned dataset
                csv_bytes = cleaned_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Cleaned Dataset (CSV)",
                    data=csv_bytes,
                    file_name="cleaned_ecommerce_reviews.csv",
                    mime="text/csv"
                )

        except Exception as e:
            st.error(f"Error reading file: {e}")

with tab_system_data:
    st.subheader("Configured System Datasets")
    raw_files = list(config.RAW_DATA_DIR.glob("*"))
    processed_files = list(config.PROCESSED_DATA_DIR.glob("*"))

    st.markdown("**Raw Datasets (`data/raw/`):**")
    if raw_files:
        raw_info = [{"Filename": f.name, "Size (KB)": round(f.stat().st_size / 1024, 1)} for f in raw_files]
        st.dataframe(pd.DataFrame(raw_info), use_container_width=True, hide_index=True)
    else:
        st.write("No files in raw directory. Run `python training/download_data.py`.")

    st.markdown("**Processed Splits (`data/processed/`):**")
    if processed_files:
        proc_info = [{"Filename": f.name, "Size (KB)": round(f.stat().st_size / 1024, 1)} for f in processed_files]
        st.dataframe(pd.DataFrame(proc_info), use_container_width=True, hide_index=True)
    else:
        st.write("No files in processed directory. Run `python training/preprocess.py`.")

with tab_stats:
    st.subheader("Official SemEval-2014 Dataset Statistics")
    if config.DATASET_REPORT_PATH.exists():
        with open(config.DATASET_REPORT_PATH, "r", encoding="utf-8") as f:
            report_data = json.load(f)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Total Raw Sentences", report_data.get("total_raw_records", 0))
        with c2:
            st.metric("Deduplicated Sentences", report_data.get("valid_deduplicated_records", 0))
        with c3:
            st.metric("Aspect Annotations", report_data.get("total_aspect_mentions", 0))
        with c4:
            st.metric("Unique Aspect Terms", report_data.get("unique_aspect_terms_count", 0))

        st.markdown("#### Sentiment Distribution")
        st.json(report_data.get("sentiment_distribution", {}))

        st.markdown("#### Split Breakdown")
        st.json(report_data.get("split_counts", {}))

        st.markdown("#### Most Frequent Ground-Truth Aspects")
        if "top_15_aspects" in report_data:
            st.dataframe(pd.DataFrame(report_data["top_15_aspects"]), use_container_width=True, hide_index=True)
    else:
        st.info("Dataset report not found. Run preprocessing to generate statistics.")
