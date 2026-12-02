"""
Page 7: Model Training.
Interactive interface to train genuine Aspect Extraction and Aspect Sentiment models.
Displays hyperparameters, executes actual Python training pipelines,
records runs in SQLite, and displays live validation metrics.
"""

import streamlit as st
import pandas as pd
import json
import time
from pathlib import Path
import config
from src.database import get_training_runs, SessionLocal, TrainingRun
from src.ui_components import apply_custom_styles, render_sidebar_info

st.set_page_config(page_title="Model Training - ABSA", page_icon="⚙️", layout="wide")
apply_custom_styles()
render_sidebar_info()

st.markdown('<div class="main-header">⚙️ Machine Learning Model Training</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Train supervised sequence taggers and sentiment classifiers on SemEval-2014 corpora</div>', unsafe_allow_html=True)

tab_train, tab_history, tab_eval_report = st.tabs(["🚀 Execute Training", "📜 Training Run History", "📑 Held-Out Test Evaluation"])

with tab_train:
    st.subheader("Configure Training Job")

    col_target, col_arch = st.columns(2)
    with col_target:
        model_task = st.selectbox(
            "Select Target Task:",
            ["Aspect Term Extraction (Model A)", "Aspect Sentiment Classification (Model B)"]
        )

    with col_arch:
        architecture = st.selectbox(
            "Model Architecture:",
            ["Feature-Engineered Baseline (Logistic Regression)", "Transformer Encoder (prajjwal1/bert-tiny)"]
        )

    c1, c2, c3 = st.columns(3)
    with c1:
        epochs = st.slider("Epochs / Iterations:", min_value=1, max_value=10, value=3)
    with c2:
        batch_size = st.select_slider("Batch Size:", options=[8, 16, 32, 64], value=16)
    with c3:
        learning_rate = st.selectbox("Learning Rate:", [1e-4, 2e-5, 5e-5, 1e-3], index=1)

    train_data_path = config.PROCESSED_DATA_DIR / "train.json"
    val_data_path = config.PROCESSED_DATA_DIR / "val.json"

    if not train_data_path.exists():
        st.error("Processed training splits not found! Please run preprocessing on Page 6 first.")
    else:
        if st.button("🚀 Start Model Training", type="primary"):
            st.info("Beginning genuine training run. Please wait while the model fits...")

            with open(train_data_path, "r", encoding="utf-8") as f:
                train_data = json.load(f)
            with open(val_data_path, "r", encoding="utf-8") as f:
                val_data = json.load(f)

            progress_bar = st.progress(0.2)
            status_text = st.empty()

            status_text.text("Extracting training features and building matrices...")

            if "Aspect Term Extraction" in model_task:
                from training.train_aspect_extraction import train_baseline
                progress_bar.progress(0.5)
                status_text.text("Fitting sequence tagger...")
                metrics = train_baseline(train_data, val_data)
                progress_bar.progress(1.0)
                status_text.text("Training completed successfully!")

                st.success("🎉 Aspect Term Extractor trained and artifact saved to `models/aspect_extractor_baseline.joblib`!")

                m_col1, m_col2, m_col3 = st.columns(3)
                with m_col1:
                    st.metric("Macro Precision", f"{metrics['aspect_p']:.4f}")
                with m_col2:
                    st.metric("Macro Recall", f"{metrics['aspect_r']:.4f}")
                with m_col3:
                    st.metric("Macro F1-Score", f"{metrics['aspect_f1']:.4f}")

            else:
                from training.train_sentiment import train_baseline_sentiment
                progress_bar.progress(0.5)
                status_text.text("Fitting aspect sentiment classifier...")
                metrics = train_baseline_sentiment(train_data, val_data)
                progress_bar.progress(1.0)
                status_text.text("Training completed successfully!")

                st.success("🎉 Aspect Sentiment Classifier trained and artifact saved to `models/sentiment_classifier_baseline.joblib`!")

                m_col1, m_col2, m_col3 = st.columns(3)
                with m_col1:
                    st.metric("Validation Accuracy", f"{metrics['accuracy']:.4f}")
                with m_col2:
                    st.metric("Validation Macro-F1", f"{metrics['macro_f1']:.4f}")
                with m_col3:
                    st.metric("Positive Class F1", f"{metrics['per_class']['positive']['f1']:.4f}")

            # Reload singleton pipelines
            from src.aspect_extractor import default_aspect_extractor
            from src.sentiment_classifier import default_sentiment_classifier
            default_aspect_extractor._load_active_model()
            default_sentiment_classifier._load_active_model()
            st.info("Active inference pipelines successfully reloaded with newly trained model weights.")

with tab_history:
    st.subheader("Persisted Training Runs in SQLite")
    runs = get_training_runs()
    if runs:
        rows = []
        for r in runs:
            m = r.get("metrics", {})
            rows.append({
                "Run ID": r["id"],
                "Model Task": r["model_type"],
                "Architecture": r["architecture"],
                "Epochs": r["epochs"],
                "Status": r["status"],
                "Key Metric": m.get("accuracy") or m.get("aspect_f1") or "N/A",
                "Timestamp": r["created_at"]
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.write("No recorded training runs yet.")

with tab_eval_report:
    st.subheader("Official Held-Out Test Evaluation Report")
    if config.EVALUATION_JSON_PATH.exists():
        with open(config.EVALUATION_JSON_PATH, "r", encoding="utf-8") as f:
            eval_data = json.load(f)

        st.markdown(f"**Benchmark Dataset:** `{eval_data.get('evaluation_dataset', 'Held-Out Test')}`")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Model A: Aspect Term Extractor")
            a_metrics = eval_data.get("aspect_extraction", {})
            if a_metrics.get("status") == "EVALUATED":
                st.write(f"- **Token Macro F1:** {a_metrics.get('token_macro_f1')}")
                st.write(f"- **Term Span Precision:** {a_metrics.get('term_span_precision')}")
                st.write(f"- **Term Span Recall:** {a_metrics.get('term_span_recall')}")
                st.write(f"- **Term Span F1:** {a_metrics.get('term_span_f1')}")
                st.write(f"- **Exact Matches:** {a_metrics.get('exact_matched_terms')} / {a_metrics.get('total_gold_terms')}")
            else:
                st.write("Status: Not yet evaluated.")

        with c2:
            st.markdown("#### Model B: Aspect Sentiment Classifier")
            s_metrics = eval_data.get("sentiment_classification", {})
            if s_metrics.get("status") == "EVALUATED":
                st.write(f"- **Accuracy:** {s_metrics.get('accuracy')}")
                st.write(f"- **Macro-F1:** {s_metrics.get('macro_f1')}")
                st.write(f"- **Positive F1:** {s_metrics.get('per_class', {}).get('positive', {}).get('f1')}")
                st.write(f"- **Negative F1:** {s_metrics.get('per_class', {}).get('negative', {}).get('f1')}")
                st.write(f"- **Neutral F1:** {s_metrics.get('per_class', {}).get('neutral', {}).get('f1')}")
            else:
                st.write("Status: Not yet evaluated.")

        if config.EVALUATION_CSV_PATH.exists():
            df_csv = pd.read_csv(config.EVALUATION_CSV_PATH)
            st.markdown("#### Tabular Evaluation Metrics")
            st.dataframe(df_csv, use_container_width=True, hide_index=True)
    else:
        st.info("Evaluation report not found. Run `python training/evaluate.py` to generate.")
