"""
Model Evaluation Module.
Evaluates trained models on held-out test data (data/processed/test.json).
Computes Precision, Recall, F1 for aspect extraction.
Computes Accuracy, Macro-F1, Per-class Precision/Recall, and Confusion Matrix for sentiment.
Saves measured reports to reports/evaluation.json and reports/evaluation.csv.
"""

import sys
from pathlib import Path
import json
import pandas as pd
import numpy as np

# Add root directory to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.aspect_extractor import BaselineAspectExtractor
from src.sentiment_classifier import BaselineSentimentClassifier
from src.preprocessing import align_bio_labels
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix


def evaluate_models():
    print("=" * 65)
    print("Model Evaluation on Held-Out Test Data")
    print("=" * 65)

    test_file = config.PROCESSED_DATA_DIR / "test.json"
    if not test_file.exists():
        print(f"Error: {test_file} does not exist. Run preprocessing first.")
        sys.exit(1)

    with open(test_file, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    print(f"Loaded {len(test_data)} test sentences.")

    # 1. Evaluate Aspect Extraction Model (Model A)
    print("\n--- Evaluating Model A: Aspect Term Extractor ---")
    aspect_model = BaselineAspectExtractor()
    has_aspect_model = aspect_model.load(config.BASELINE_ASPECT_MODEL_PATH)

    if not has_aspect_model:
        print("[WARNING] Trained aspect model artifact not found. Please train first.")
        aspect_metrics = {"status": "NOT_TRAINED"}
    else:
        y_true_bio = []
        y_pred_bio = []

        total_gold_terms = 0
        extracted_pred_terms = 0
        exact_matches = 0

        for item in test_data:
            text = item["text"]
            aspects = item.get("aspects", [])
            tokens, bio_tags, spans = align_bio_labels(text, aspects)
            if not tokens:
                continue

            preds = aspect_model.predict_tokens(tokens)
            y_true_bio.extend(bio_tags)
            y_pred_bio.extend(preds)

            # Span-level extraction evaluation
            gold_spans = {asp["term"].strip().lower() for asp in aspects if asp.get("term")}
            extracted = aspect_model.extract_aspects(text)
            pred_spans = {asp["term"].strip().lower() for asp in extracted if asp.get("term")}

            total_gold_terms += len(gold_spans)
            extracted_pred_terms += len(pred_spans)
            exact_matches += len(gold_spans.intersection(pred_spans))

        # Token-level BIO metrics
        p_bio, r_bio, f1_bio, _ = precision_recall_fscore_support(
            y_true_bio, y_pred_bio, labels=["B-ASP", "I-ASP", "O"], average=None, zero_division=0
        )
        macro_p_bio, macro_r_bio, macro_f1_bio, _ = precision_recall_fscore_support(
            y_true_bio, y_pred_bio, labels=["B-ASP", "I-ASP"], average="macro", zero_division=0
        )

        # Term-level span metrics
        span_precision = exact_matches / max(1, extracted_pred_terms)
        span_recall = exact_matches / max(1, total_gold_terms)
        span_f1 = (2 * span_precision * span_recall) / max(1e-6, span_precision + span_recall)

        aspect_metrics = {
            "status": "EVALUATED",
            "token_macro_precision": round(float(macro_p_bio), 4),
            "token_macro_recall": round(float(macro_r_bio), 4),
            "token_macro_f1": round(float(macro_f1_bio), 4),
            "b_asp_f1": round(float(f1_bio[0]), 4),
            "i_asp_f1": round(float(f1_bio[1]), 4),
            "term_span_precision": round(float(span_precision), 4),
            "term_span_recall": round(float(span_recall), 4),
            "term_span_f1": round(float(span_f1), 4),
            "total_gold_terms": total_gold_terms,
            "total_predicted_terms": extracted_pred_terms,
            "exact_matched_terms": exact_matches
        }

        print(f"Token-Level BIO Macro Precision: {aspect_metrics['token_macro_precision']:.4f}")
        print(f"Token-Level BIO Macro Recall:    {aspect_metrics['token_macro_recall']:.4f}")
        print(f"Token-Level BIO Macro F1:        {aspect_metrics['token_macro_f1']:.4f}")
        print(f"Term-Level Span Precision:       {aspect_metrics['term_span_precision']:.4f}")
        print(f"Term-Level Span Recall:          {aspect_metrics['term_span_recall']:.4f}")
        print(f"Term-Level Span F1:              {aspect_metrics['term_span_f1']:.4f}")

    # 2. Evaluate Sentiment Classification Model (Model B)
    print("\n--- Evaluating Model B: Aspect Sentiment Classifier ---")
    sent_model = BaselineSentimentClassifier()
    has_sent_model = sent_model.load(config.BASELINE_SENTIMENT_MODEL_PATH)

    if not has_sent_model:
        print("[WARNING] Trained sentiment model artifact not found. Please train first.")
        sentiment_metrics = {"status": "NOT_TRAINED"}
    else:
        y_true_sent = []
        y_pred_sent = []

        for item in test_data:
            text = item["text"]
            for asp in item.get("aspects", []):
                term = asp.get("term", "").strip()
                pol = asp.get("polarity", "neutral").lower()
                if not term or pol not in config.POLARITY_LABELS:
                    continue

                res = sent_model.predict(text, term)
                y_true_sent.append(pol)
                y_pred_sent.append(res["sentiment"])

        acc = accuracy_score(y_true_sent, y_pred_sent)
        macro_f1 = f1_score(y_true_sent, y_pred_sent, average="macro", zero_division=0)
        report_dict = classification_report(y_true_sent, y_pred_sent, labels=config.POLARITY_LABELS, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_true_sent, y_pred_sent, labels=config.POLARITY_LABELS)

        sentiment_metrics = {
            "status": "EVALUATED",
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(macro_f1), 4),
            "total_test_instances": len(y_true_sent),
            "per_class": {
                cls: {
                    "precision": round(report_dict[cls]["precision"], 4),
                    "recall": round(report_dict[cls]["recall"], 4),
                    "f1": round(report_dict[cls]["f1-score"], 4),
                    "support": int(report_dict[cls]["support"])
                }
                for cls in config.POLARITY_LABELS
            },
            "confusion_matrix": {
                "labels": config.POLARITY_LABELS,
                "matrix": cm.tolist()
            }
        }

        print(f"Test Accuracy:  {sentiment_metrics['accuracy']:.4f}")
        print(f"Test Macro-F1:  {sentiment_metrics['macro_f1']:.4f}")
        print("Per-class performance:")
        for cls in config.POLARITY_LABELS:
            c_info = sentiment_metrics["per_class"][cls]
            print(f"  {cls.capitalize():<8}: P={c_info['precision']:.4f}, R={c_info['recall']:.4f}, F1={c_info['f1']:.4f} (n={c_info['support']})")

    # Combine into evaluation report
    combined_report = {
        "evaluation_dataset": "SemEval-2014 Task 4 Laptops Held-Out Gold Test Set",
        "aspect_extraction": aspect_metrics,
        "sentiment_classification": sentiment_metrics
    }

    # Save to JSON
    with open(config.EVALUATION_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(combined_report, f, indent=2)
    print(f"\n[OK] Saved evaluation JSON: {config.EVALUATION_JSON_PATH}")

    # Save to CSV
    csv_rows = []
    if aspect_metrics.get("status") == "EVALUATED":
        csv_rows.append({"Model": "Aspect Extractor", "Metric": "Token Macro F1", "Value": aspect_metrics["token_macro_f1"]})
        csv_rows.append({"Model": "Aspect Extractor", "Metric": "Span Precision", "Value": aspect_metrics["term_span_precision"]})
        csv_rows.append({"Model": "Aspect Extractor", "Metric": "Span Recall", "Value": aspect_metrics["term_span_recall"]})
        csv_rows.append({"Model": "Aspect Extractor", "Metric": "Span F1", "Value": aspect_metrics["term_span_f1"]})

    if sentiment_metrics.get("status") == "EVALUATED":
        csv_rows.append({"Model": "Sentiment Classifier", "Metric": "Accuracy", "Value": sentiment_metrics["accuracy"]})
        csv_rows.append({"Model": "Sentiment Classifier", "Metric": "Macro F1", "Value": sentiment_metrics["macro_f1"]})
        for cls in config.POLARITY_LABELS:
            csv_rows.append({"Model": f"Sentiment ({cls})", "Metric": "F1-Score", "Value": sentiment_metrics["per_class"][cls]["f1"]})

    if csv_rows:
        pd.DataFrame(csv_rows).to_csv(config.EVALUATION_CSV_PATH, index=False)
        print(f"[OK] Saved evaluation CSV: {config.EVALUATION_CSV_PATH}")

    print("=" * 65)
    print("Evaluation completed.")
    print("=" * 65)


if __name__ == "__main__":
    evaluate_models()
