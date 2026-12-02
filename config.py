"""
Configuration module for E-Commerce Aspect-Based Review Summarizer.
Contains file paths, default hyperparameters, aspect category definitions,
and application styling colors.
"""

from pathlib import Path
import os
import torch

# Base directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLES_DATA_DIR = DATA_DIR / "samples"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Ensure runtime directories exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, SAMPLES_DATA_DIR, MODELS_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Database
DB_FILE = DATA_DIR / "ecommerce_absa.db"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DB_FILE.as_posix()}")

# Hardware device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model paths
BASELINE_ASPECT_MODEL_PATH = MODELS_DIR / "aspect_extractor_baseline.joblib"
BASELINE_SENTIMENT_MODEL_PATH = MODELS_DIR / "sentiment_classifier_baseline.joblib"
TRANSFORMER_ASPECT_DIR = MODELS_DIR / "aspect_extractor_transformer"
TRANSFORMER_SENTIMENT_DIR = MODELS_DIR / "sentiment_classifier_transformer"

# Pretrained transformer backbone for lightweight/CPU execution
TRANSFORMER_BACKBONE = os.getenv("TRANSFORMER_BACKBONE", "prajjwal1/bert-tiny")

# Aspect Labels
BIO_LABELS = ["O", "B-ASP", "I-ASP"]
ID2LABEL_BIO = {0: "O", 1: "B-ASP", 2: "I-ASP"}
LABEL2ID_BIO = {"O": 0, "B-ASP": 1, "I-ASP": 2}

# Sentiment Labels
POLARITY_LABELS = ["negative", "neutral", "positive"]
ID2POLARITY = {0: "negative", 1: "neutral", 2: "positive"}
POLARITY2ID = {"negative": 0, "neutral": 1, "positive": 2}

# Polarity Mapping for various raw datasets
POLARITY_MAP = {
    "positive": "positive",
    "1": "positive",
    1: "positive",
    "+1": "positive",
    "pos": "positive",
    "negative": "negative",
    "-1": "negative",
    -1: "negative",
    "neg": "negative",
    "neutral": "neutral",
    "0": "neutral",
    0: "neutral",
    "neu": "neutral",
    "conflict": "neutral",  # Map dual/conflict to neutral or separate handling
}

# Aspect Categories and Keyword Lexicon for mapping extracted terms
ASPECT_CATEGORIES = {
    "Battery": [
        "battery", "battery life", "charge", "charger", "charging", "power", "drain",
        "drains", "discharging", "standby", "ac adapter", "power supply", "cord"
    ],
    "Camera": [
        "camera", "lens", "photo", "picture", "pictures", "image", "images", "video",
        "resolution", "webcam", "megapixels", "selfie", "autofocus", "sensor", "optics"
    ],
    "Display": [
        "screen", "display", "monitor", "brightness", "panel", "oled", "ips", "lcd",
        "pixels", "touch", "touchscreen", "retina", "resolution", "contrast", "refresh rate",
        "viewing angle", "colors", "matte"
    ],
    "Performance": [
        "speed", "processor", "cpu", "ram", "gpu", "graphics", "lag", "smooth", "fast",
        "slow", "boot", "boot time", "responsive", "responsiveness", "multitasking",
        "performance", "memory", "storage", "ssd", "hard drive", "core", "snappy"
    ],
    "Price": [
        "price", "cost", "expensive", "cheap", "value", "budget", "affordable", "worth",
        "dollar", "deal", "money", "overpriced", "price point", "economical", "bargain"
    ],
    "Quality": [
        "build", "build quality", "quality", "material", "materials", "durable", "durability",
        "sturdy", "finish", "solid", "plastic", "aluminum", "hinge", "craftsmanship",
        "workmanship", "rugged", "reliability", "reliable"
    ],
    "Design & Portability": [
        "design", "look", "looks", "weight", "portable", "portability", "light", "lightweight",
        "heavy", "compact", "sleek", "ergonomics", "form factor", "size", "slim", "aesthetic"
    ],
    "Audio & Sound": [
        "sound", "speaker", "speakers", "audio", "volume", "bass", "microphone", "mic",
        "sound quality", "headphone", "jack", "treble", "clarity", "acoustic"
    ],
    "Heat & Noise": [
        "heat", "warm", "hot", "fan", "fans", "temperature", "thermal", "cooling",
        "loud", "quiet", "noise", "overheating", "overheat", "fan noise"
    ],
    "Connectivity & Ports": [
        "port", "ports", "usb", "hdmi", "wifi", "wi-fi", "bluetooth", "wireless",
        "internet", "ethernet", "connection", "connectivity", "cable", "sd slot", "jack"
    ],
    "Delivery & Packaging": [
        "delivery", "shipping", "shipped", "arrived", "package", "packaging", "box",
        "carrier", "courier", "ontime", "damaged", "protection"
    ],
    "Customer Service": [
        "service", "customer service", "support", "tech support", "warranty", "return",
        "refund", "exchange", "representative", "seller", "repairs"
    ]
}

# UI / Plotly Color Theme
THEME_COLORS = {
    "positive": "#2ecc71",  # Vibrant green
    "negative": "#e74c3c",  # Vibrant red
    "neutral": "#f39c12",   # Amber / yellow
    "primary": "#3498db",   # Blue
    "secondary": "#9b59b6", # Purple
    "dark": "#2c3e50",      # Dark slate
    "light": "#ecf0f1",     # Light gray
    "background": "#ffffff",
    "card_bg": "#f8f9fa",
}

# Reports
EVALUATION_JSON_PATH = REPORTS_DIR / "evaluation.json"
EVALUATION_CSV_PATH = REPORTS_DIR / "evaluation.csv"
DATASET_REPORT_PATH = REPORTS_DIR / "dataset_report.json"
