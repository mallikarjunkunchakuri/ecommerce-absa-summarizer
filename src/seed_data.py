"""
Database seeding script.
Analyzes sample products and reviews using the trained models,
and populates the database with initial products, reviews, aspect predictions, and analysis history.
"""

import sys
from pathlib import Path
import pandas as pd

# Add root directory to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.database import init_db, save_analysis_session, get_overall_stats
from src.analytics import analyze_reviews_batch


def seed_database():
    print("Seeding database with verified demonstration records...")
    init_db()

    csv_path = config.SAMPLES_DATA_DIR / "sample_reviews.csv"
    if not csv_path.exists():
        print(f"Sample CSV {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    products = df["product_name"].unique()

    for p_name in products:
        p_df = df[df["product_name"] == p_name]
        reviews_list = []
        for idx, row in p_df.iterrows():
            reviews_list.append({
                "id": str(idx),
                "text": row["review_text"],
                "rating": row["rating"],
                "source": "sample_ecommerce"
            })

        print(f"Analyzing {len(reviews_list)} sample reviews for product: '{p_name}'...")
        analysis_res = analyze_reviews_batch(reviews_list, product_name=p_name)
        summary_text = analysis_res["summary"]["overall_summary"]

        history_id = save_analysis_session(
            product_name=p_name,
            reviews_data=analysis_res["processed_records"],
            summary_text=summary_text
        )
        print(f"  [OK] Saved '{p_name}' (History ID #{history_id}) with {analysis_res['total_aspects']} aspect predictions.")

    stats = get_overall_stats()
    print("\nDatabase Seeding Summary:")
    print(f"  Total Products: {stats['total_products']}")
    print(f"  Total Reviews:  {stats['total_reviews']}")
    print(f"  Total Aspects:  {stats['total_aspects']}")
    print(f"  Positive:       {stats['positive_count']}")
    print(f"  Negative:       {stats['negative_count']}")
    print(f"  Neutral:        {stats['neutral_count']}")


if __name__ == "__main__":
    seed_database()
