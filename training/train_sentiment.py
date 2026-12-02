"""
Training script for Model B: Aspect-Based Sentiment Classification.
Trains supervised classifier predicting sentiment (positive, negative, neutral) for target aspects.
Evaluates on validation split, generates classification metrics, and saves model artifacts.
"""

import sys
from pathlib import Path
import json
import argparse
import time

# Add root directory to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.sentiment_classifier import BaselineSentimentClassifier
from src.database import record_training_run
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix


def train_baseline_sentiment(train_data, val_data):
    print("\n--- Training Supervised Aspect Sentiment Classifier (TF-IDF + Negation + Lexicon + LogisticRegression) ---")
    start_time = time.time()

    model = BaselineSentimentClassifier()
    model.fit(train_data)
    train_duration = round(time.time() - start_time, 2)
    print(f"Model fitting completed in {train_duration}s.")

    # Validation evaluation
    y_true = []
    y_pred = []

    for item in val_data:
        text = item["text"]
        for asp in item.get("aspects", []):
            term = asp.get("term", "").strip()
            pol = asp.get("polarity", "neutral").lower()
            if not term or pol not in config.POLARITY_LABELS:
                continue

            pred_res = model.predict(text, term)
            y_true.append(pol)
            y_pred.append(pred_res["sentiment"])

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=config.POLARITY_LABELS)
    report_dict = classification_report(y_true, y_pred, labels=config.POLARITY_LABELS, output_dict=True, zero_division=0)

    metrics = {
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "per_class": {
            cls: {
                "precision": round(report_dict[cls]["precision"], 4),
                "recall": round(report_dict[cls]["recall"], 4),
                "f1": round(report_dict[cls]["f1-score"], 4),
                "support": int(report_dict[cls]["support"])
            }
            for cls in config.POLARITY_LABELS
        },
        "confusion_matrix": cm.tolist(),
        "train_time_sec": train_duration
    }

    print("\nValidation Performance (Aspect Sentiment):")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Macro-F1:  {metrics['macro_f1']:.4f}")
    print("  Per-class metrics:")
    for cls in config.POLARITY_LABELS:
        m = metrics["per_class"][cls]
        print(f"    - {cls.capitalize():<8}: P={m['precision']:.4f}, R={m['recall']:.4f}, F1={m['f1']:.4f} (n={m['support']})")

    # Save artifact
    print(f"\nSaving sentiment classifier artifact to: {config.BASELINE_SENTIMENT_MODEL_PATH}")
    model.save(config.BASELINE_SENTIMENT_MODEL_PATH)

    # Record in database
    run_id = record_training_run(
        model_type="sentiment_classifier",
        architecture="baseline_logistic_regression",
        epochs=1,
        batch_size=len(train_data),
        learning_rate=0.0,
        metrics=metrics,
        status="COMPLETED"
    )
    print(f"[OK] Training run #{run_id} persisted to SQLite database.")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train Aspect-Based Sentiment Classifier")
    parser.add_argument("--model_type", type=str, default="baseline", choices=["baseline", "transformer"], help="Model architecture")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="Learning rate")
    args = parser.parse_args()

    train_file = config.PROCESSED_DATA_DIR / "train.json"
    val_file = config.PROCESSED_DATA_DIR / "val.json"

    if not train_file.exists() or not val_file.exists():
        print("Processed data not found. Running training/preprocess.py first...")
        from training import preprocess
        preprocess.main()

    with open(train_file, "r", encoding="utf-8") as f:
        train_data = json.load(f)
    with open(val_file, "r", encoding="utf-8") as f:
        val_data = json.load(f)

    print(f"Loaded {len(train_data)} training and {len(val_data)} validation records.")

    train_baseline_sentiment(train_data, val_data)


if __name__ == "__main__":
    main()
