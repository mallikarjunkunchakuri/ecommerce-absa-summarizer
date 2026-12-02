"""
Reusable UI styling and Streamlit helper components.
Provides standard layout, metric cards, sentiment badges, and sidebar utilities.
"""

import streamlit as st
import config


def apply_custom_styles():
    """Injects professional, modern academic CSS styling."""
    st.markdown("""
        <style>
        /* General layout and typography */
        .main-header {
            font-size: 2.2rem;
            font-weight: 700;
            color: #1e293b;
            margin-bottom: 0.25rem;
        }
        .sub-header {
            font-size: 1.05rem;
            color: #64748b;
            margin-bottom: 1.5rem;
        }
        /* Metric cards */
        .metric-card {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 16px 20px;
            text-align: center;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }
        .metric-val {
            font-size: 1.8rem;
            font-weight: 700;
            color: #0f172a;
        }
        .metric-label {
            font-size: 0.85rem;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        /* Sentiment Badges */
        .badge {
            display: inline-block;
            padding: 3px 10px;
            font-size: 0.8rem;
            font-weight: 600;
            border-radius: 9999px;
            text-transform: uppercase;
        }
        .badge-positive {
            background-color: #dcfce7;
            color: #15803d;
            border: 1px solid #86efac;
        }
        .badge-negative {
            background-color: #fee2e2;
            color: #b91c1c;
            border: 1px solid #fca5a5;
        }
        .badge-neutral {
            background-color: #fef3c7;
            color: #b45309;
            border: 1px solid #fde68a;
        }
        .badge-returned {
            background-color: #fee2e2;
            color: #b91c1c;
            border: 1px solid #f87171;
        }
        .badge-exchange {
            background-color: #ffedd5;
            color: #c2410c;
            border: 1px solid #fdba74;
        }
        .badge-kept {
            background-color: #dcfce7;
            color: #15803d;
            border: 1px solid #86efac;
        }
        .badge-not-returned {
            background-color: #f1f5f9;
            color: #475569;
            border: 1px solid #cbd5e1;
        }
        .quote-box {
            background-color: #f1f5f9;
            border-left: 4px solid #3b82f6;
            padding: 10px 14px;
            margin: 8px 0;
            border-radius: 4px;
            font-style: italic;
            font-size: 0.92rem;
            color: #334155;
        }
        </style>
    """, unsafe_allow_html=True)


def render_sentiment_badge(sentiment: str) -> str:
    """Returns HTML string of a colored sentiment badge."""
    sent = sentiment.lower()
    if sent == "positive":
        return '<span class="badge badge-positive">Positive</span>'
    elif sent == "negative":
        return '<span class="badge badge-negative">Negative</span>'
    else:
        return '<span class="badge badge-neutral">Neutral</span>'


def render_return_badge(return_status: str) -> str:
    """Returns HTML string of a return status badge."""
    status = (return_status or "Not Returned").strip()
    if status == "Returned":
        return '<span class="badge badge-returned">🔄 Product Returned</span>'
    elif status == "Exchange/Replacement":
        return '<span class="badge badge-exchange">🔁 Replacement/Exchange</span>'
    elif status == "Kept":
        return '<span class="badge badge-kept">✅ Kept by Customer</span>'
    else:
        return '<span class="badge badge-not-returned">📦 Retained / Not Returned</span>'


def render_sidebar_info():
    """Renders consistent sidebar documentation and system status."""
    st.sidebar.markdown("---")
    st.sidebar.subheader("System Status")
    has_aspect_m = config.BASELINE_ASPECT_MODEL_PATH.exists()
    has_sent_m = config.BASELINE_SENTIMENT_MODEL_PATH.exists()

    st.sidebar.markdown(f"**Aspect Extractor:** {'🟢 Active' if has_aspect_m else '🟡 Heuristic'}")
    st.sidebar.markdown(f"**Sentiment Model:** {'🟢 Active' if has_sent_m else '🟡 Heuristic'}")
    st.sidebar.markdown(f"**Compute Device:** `{config.DEVICE.upper()}`")
    st.sidebar.caption("E-Commerce Aspect-Based Review Summarizer v1.0.0 (SemEval-2014 ABSA)")
