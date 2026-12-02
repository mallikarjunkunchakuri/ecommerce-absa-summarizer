# 🛍️ E-Commerce Aspect-Based Review Summarizer

An end-to-end, academic-grade Machine Learning and Natural Language Processing (NLP) system built from scratch in Python. It decomposes unstructured e-commerce customer reviews into fine-grained product aspects, predicts targeted aspect-level sentiments, and synthesizes evidence-backed extractive summaries with multi-page interactive Streamlit dashboards.

---

## 📑 Table of Contents

- [Overview & Problem Statement](#overview--problem-statement)
- [Architecture & Machine Learning Pipeline](#architecture--machine-learning-pipeline)
  - [Model A: Aspect Term Extractor (Sequence Tagger)](#model-a-aspect-term-extractor-sequence-tagger)
  - [Model B: Aspect-Based Sentiment Classifier](#model-b-aspect-based-sentiment-classifier)
  - [Model C: Aspect Category Mapper](#model-c-aspect-category-mapper)
  - [Model D: Extractive Review Summarizer](#model-d-extractive-review-summarizer)
- [Key Features & Multi-Page Application](#key-features--multi-page-application)
- [Project Directory Structure](#project-directory-structure)
- [Dataset Benchmark](#dataset-benchmark)
- [Empirical Evaluation Results](#empirical-evaluation-results)
- [Installation & Execution Guide (Windows)](#installation--execution-guide-windows)
- [Running Automated Tests](#running-automated-tests)
- [Database Schema](#database-schema)
- [Remaining Limitations & Future Work](#remaining-limitations--future-work)

---

## 📌 Overview & Problem Statement

Standard sentiment analysis reduces an entire customer review to a single binary or 5-star rating. This conceals critical actionable insights:
- *"The camera is excellent, but the battery drains quickly."* (Positive on Camera, Negative on Battery)
- *"The delivery was late, but the product quality is good."* (Negative on Delivery, Positive on Quality)

This project solves this challenge by developing a fine-grained **Aspect-Based Sentiment Analysis (ABSA)** pipeline trained on the **SemEval-2014 Task 4** dataset, coupled with real Amazon product reviews and SQLite persistence.

---

## 🏛️ Architecture & Machine Learning Pipeline

```
Raw Customer Reviews (CSV / JSON / Text Area / SemEval XML)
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

### Model A: Aspect Term Extractor (Sequence Tagger)
- **Token Classification Scheme:** `B-ASP` (Beginning of aspect), `I-ASP` (Inside multi-word aspect), `O` (Outside).
- **Linguistic Features:** Surface token shape, word suffixes/prefixes, case sensitivity, POS tags (`pos_tag`), and symmetric bidirectional context windows (-2 to +2).
- **Classification Engine:** Supervised Logistic Regression / CRF tagger with balanced class weights and token probability decoding.

### Model B: Aspect-Based Sentiment Classifier
- **Target Context Extraction:** Locates the syntactic clause containing the aspect, isolating contrasting clauses (`but`, `however`, `although`, `while`, `;`) to prevent cross-clause sentiment contamination.
- **Feature Representation:** N-gram TF-IDF (unigrams & bigrams), negation detection (`not`, `never`, `barely`, `without`, `lack`), and directional polarity lexicons.
- **Classification Engine:** Supervised classifier predicting `positive`, `negative`, or `neutral`.

### Model C: Aspect Category Mapper
- Maps granular aspect mentions (e.g., *"retina screen"*, *"usb-c connector"*, *"fan noise"*) to canonical e-commerce dimensions:
  `Battery`, `Camera`, `Display`, `Performance`, `Price`, `Quality`, `Design & Portability`, `Audio & Sound`, `Heat & Noise`, `Connectivity & Ports`, `Delivery & Packaging`, `Customer Service`.
- Fully extensible at runtime via configuration.

### Model D: Extractive Review Summarizer
- Extracts representative customer quotes based on sentiment keyword density and sentence length.
- Summarizes positive highlights and recurring complaints backed by exact review counts (e.g., *"Reported in 3 of 4 reviews (75.0%)"*).
- Completely hallucination-free: generates only claims supported by input data.

---

## 🖥️ Key Features & Multi-Page Application

The web interface is built using Streamlit:

1. **`app.py` (Home / Overview):** System introduction, high-level dataset metrics, live instant analysis sandbox, and architectural diagram.
2. **`1_Dashboard.py`:** Metric cards (total reviews, products, aspect mentions, positive rate), interactive Plotly donut charts, category bar charts, and top praised/criticized aspects.
3. **`2_Review_Analysis.py`:** Single review, multi-line batch, or CSV file analysis with aspect extraction, confidence scores, and contrasting sentiment indicators.
4. **`3_Aspect_Analytics.py`:** Granular category frequency breakdowns, aspect-specific percentage denominators, and term frequency charts.
5. **`4_Summarization.py`:** Executive narrative summary, positive highlights, common complaints, evidence-backed buying insights (Pros/Cons), and aspect-by-aspect quote breakdowns.
6. **`5_Product_Comparison.py`:** Side-by-side comparison of 2 or more products with Net Sentiment Scores (`(Pos - Neg) / Total`), category leadership cards, and sample size reliability warnings.
7. **`6_Dataset_Management.py`:** Upload custom review CSV/JSON files, column mapping, automated cleaning/deduplication, and CSV download.
8. **`7_Model_Training.py`:** In-app model training interface with epoch/batch size controls, real execution of training routines, SQLite run persistence, and evaluation tabs.
9. **`8_Analysis_History.py`:** Audit trail of all previous review analysis sessions stored in SQLite with search, inspection, and deletion capabilities.

---

## 📂 Project Directory Structure

```text
Summarizer/
├── app.py                           # Main Streamlit application landing page
├── config.py                        # Central configuration, paths, mappings, colors
├── requirements.txt                 # Pinned dependencies for Python 3.10 / 3.11
├── README.md                        # Documentation and user manual
├── .gitignore                       # Git exclusion rules
├── .env.example                     # Environment configuration template
├── src/
│   ├── __init__.py
│   ├── database.py                  # SQLAlchemy SQLite models & CRUD operations
│   ├── data_loader.py               # Parsers for SemEval XML, SEG, Amazon JSONL, CSV
│   ├── preprocessing.py             # Normalization, BIO alignment, split generator
│   ├── aspect_extractor.py          # Model A: BIO sequence tagger pipeline
│   ├── sentiment_classifier.py      # Model B: Aspect sentiment classifier pipeline
│   ├── aspect_mapper.py             # Model C: Canonical category mapping
│   ├── summarizer.py                # Model D: Extractive evidence-based summarizer
│   ├── analytics.py                 # Multi-product comparison & Plotly chart generators
│   ├── ui_components.py             # Reusable Streamlit CSS styling & badges
│   └── seed_data.py                 # Initial database seeding script
├── training/
│   ├── __init__.py
│   ├── download_data.py             # Automated dataset downloader
│   ├── preprocess.py                # Preprocessing pipeline producing train/val/test splits
│   ├── train_aspect_extraction.py   # Training script for Model A
│   ├── train_sentiment.py           # Training script for Model B
│   └── evaluate.py                  # Comprehensive evaluation on held-out gold test data
├── pages/
│   ├── 1_Dashboard.py               # Executive analytics dashboard
│   ├── 2_Review_Analysis.py         # Single review, batch, & CSV analysis
│   ├── 3_Aspect_Analytics.py        # Granular aspect statistics & metrics
│   ├── 4_Summarization.py           # Evidence-backed extractive summaries
│   ├── 5_Product_Comparison.py      # Multi-product comparative analysis
│   ├── 6_Dataset_Management.py      # Upload, validation, & dataset inspection
│   ├── 7_Model_Training.py          # In-app model training & history
│   └── 8_Analysis_History.py        # SQLite analysis history & deletion
├── data/
│   ├── raw/                         # Raw SemEval XML & Amazon JSONL files
│   ├── processed/                   # train.json, val.json, test.json
│   ├── samples/                     # sample_reviews.csv, sample_aspect_annotated.json
│   └── ecommerce_absa.db            # SQLite database
├── models/
│   ├── aspect_extractor_baseline.joblib
│   └── sentiment_classifier_baseline.joblib
├── reports/
│   ├── dataset_report.json          # Preprocessing dataset report
│   ├── evaluation.json              # Measured test metrics (JSON)
│   └── evaluation.csv               # Measured test metrics (CSV)
└── tests/
    ├── __init__.py
    ├── test_preprocessing.py        # Text cleaning, BIO alignment tests
    ├── test_aspect_extractor.py     # Extraction & artifact tests
    ├── test_sentiment_classifier.py # Sentiment, negation, & context tests
    ├── test_summarizer.py           # Summarizer & empty-input tests
    ├── test_database.py             # SQLite CRUD lifecycle tests
    └── test_required_reviews.py     # Exact Section 11 mandatory review tests
```

---

## 📊 Dataset Benchmark

The project utilizes the authentic **SemEval-2014 Task 4 (Aspect-Based Sentiment Analysis - Laptop Domain)** dataset:
- **Total Raw Sentences:** 3,463
- **Valid Deduplicated Sentences:** 3,445
- **Total Aspect Mentions:** 2,980
- **Unique Aspect Terms:** 1,191
- **Ground-Truth Sentiment Distribution:**
  - Positive: 1,322
  - Negative: 985
  - Neutral: 673
- **Data Splits:**
  - `Train`: 2,572 sentences (1,948 aspects)
  - `Validation`: 455 sentences (394 aspects)
  - `Held-Out Gold Test`: 418 sentences (638 gold aspect instances)

---

## 📈 Empirical Evaluation Results

Measured on the **Held-Out SemEval-2014 Laptop Gold Test Set**:

### Model A: Aspect Term Extractor
| Metric | Value |
|---|---|
| Token-Level BIO Macro Precision | **0.6677** |
| Token-Level BIO Macro Recall | **0.7327** |
| Token-Level BIO Macro F1-Score | **0.6986** |
| Term-Level Span Precision | **0.5339** |
| Term-Level Span Recall | **0.6703** |
| Term-Level Span F1-Score | **0.5944** |

### Model B: Aspect-Based Sentiment Classifier
| Metric | Value | Support (n) |
|---|---|---|
| Overall Test Accuracy | **63.79%** | 638 |
| Macro-Averaged F1-Score | **0.5824** | 638 |
| Positive Class F1-Score | **0.7778** | 341 |
| Negative Class F1-Score | **0.5307** | 128 |
| Neutral Class F1-Score | **0.4385** | 169 |

---

## 💻 Installation & Execution Guide (Windows)

### 1. Prerequisites
- Python 3.10 or 3.11 installed.

### 2. Create Virtual Environment
Open PowerShell in the project directory:
```powershell
python -m venv .venv
```

### 3. Activate Virtual Environment
```powershell
.venv\Scripts\activate
```

### 4. Install Dependencies
```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Download SemEval-2014 & Amazon Datasets
```powershell
python training/download_data.py
```

### 6. Run Preprocessing Pipeline
```powershell
python training/preprocess.py
```

### 7. Train Aspect Extractor & Sentiment Classifier
```powershell
python training/train_aspect_extraction.py
python training/train_sentiment.py
```

### 8. Run Held-Out Gold Test Evaluation
```powershell
python training/evaluate.py
```

### 9. Seed Sample Demonstration Data
```powershell
python src/seed_data.py
```

### 10. Launch the Streamlit Web Application
```powershell
streamlit run app.py
```
The application will launch automatically in your browser at `http://localhost:8501`.

---

## 🧪 Running Automated Tests

Run the full Pytest test suite:
```powershell
pytest -v
```

All 20 tests pass, covering:
- Text preprocessing, HTML removal, and negation preservation.
- BIO token sequence labeling and alignment.
- Multi-aspect extraction within single sentences.
- Contrasting sentiments for different aspects in the same review:
  - *"The camera is excellent, but the battery is poor."* -> Camera: Positive, Battery: Negative.
  - *"The delivery was late, but the product quality is good."* -> Delivery: Negative, Quality: Positive.
  - *"The display is bright and beautiful."* -> Display: Positive.
  - *"The price is reasonable."* -> Price: Positive.
  - *"The battery life is average."* -> Battery Life: Neutral.
- Extractive summarization and evidence counting.
- SQLite database transactions, training history persistence, and deletion.

---

## 🗄️ Database Schema

The application uses SQLite (`data/ecommerce_absa.db`) managed via SQLAlchemy ORM:
- **`products`:** Master table for analyzed products.
- **`reviews`:** Review text, star rating, origin source, and timestamps.
- **`aspect_predictions`:** Fine-grained aspect term, canonical category, predicted sentiment, confidence score, and supporting sentence clause.
- **`analysis_history`:** Audit log of analysis sessions, review counts, and generated narrative summaries.
- **`training_runs`:** ML training run history, hyperparameters, epochs, and validation metrics.
- **`model_versions`:** Version registry for active model artifacts.

---

## 🔮 Remaining Limitations & Future Work

1. **Transformer GPU Acceleration:** While baseline models run swiftly on CPU in < 5 seconds, fine-tuning larger BERT models (e.g. `distilbert-base-uncased`) benefits from a CUDA-enabled GPU for optimal throughput.
2. **Implicit Aspect Extraction:** Current models focus on explicit aspect terms (e.g., *"the battery"*). Implicit aspects (e.g., *"it drains in an hour"* implicitly referring to battery) require dependency parsing or prompting.
3. **Multilingual Expansion:** The pipeline is tuned for English product reviews; future releases can integrate multilingual encoders (e.g., `xlm-roberta`) to support global marketplaces.
