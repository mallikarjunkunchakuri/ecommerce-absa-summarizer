"""
Dataset preprocessing script.
Parses raw SemEval XML datasets, cleans text, aligns BIO annotations,
creates leak-free train/val/test splits, saves processed data,
and produces a dataset report in reports/dataset_report.json.
"""

import sys
from pathlib import Path
import json

# Add root directory to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.data_loader import parse_semeval_xml, parse_semeval_seg
from src.preprocessing import (
    prepare_dataset_splits,
    generate_dataset_report,
    save_processed_splits
)


def main():
    print("=" * 60)
    print("Data Preprocessing and Dataset Split Pipeline")
    print("=" * 60)

    raw_laptop_xml = config.RAW_DATA_DIR / "laptops_train.xml"
    if not raw_laptop_xml.exists():
        print(f"Error: {raw_laptop_xml} not found. Run training/download_data.py first.")
        sys.exit(1)

    print(f"Parsing raw SemEval Laptop XML from: {raw_laptop_xml}")
    laptop_records = parse_semeval_xml(raw_laptop_xml)
    print(f"Loaded {len(laptop_records)} sentences from laptop training XML.")

    # Check if dedicated gold test set is available
    gold_seg = config.RAW_DATA_DIR / "laptops_test_gold.seg"
    has_gold_test = gold_seg.exists()

    if has_gold_test:
        print(f"Parsing official gold test set from: {gold_seg}")
        gold_test_records = parse_semeval_seg(gold_seg)
        print(f"Loaded {len(gold_test_records)} distinct sentences ({sum(len(r['aspects']) for r in gold_test_records)} aspect instances) from gold test set.")

        # Split laptop_records into 85% train and 15% validation
        train_data, val_data, _ = prepare_dataset_splits(
            laptop_records,
            train_ratio=0.85,
            val_ratio=0.15,
            test_ratio=0.0,
            random_seed=42
        )
        test_data = gold_test_records
    else:
        # Standard 70/15/15 split
        train_data, val_data, test_data = prepare_dataset_splits(
            laptop_records,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            random_seed=42
        )

    print(f"Train split: {len(train_data)} records ({sum(len(r['aspects']) for r in train_data)} aspects)")
    print(f"Validation split: {len(val_data)} records ({sum(len(r['aspects']) for r in val_data)} aspects)")
    print(f"Test split: {len(test_data)} records ({sum(len(r['aspects']) for r in test_data)} aspects)")

    # Save processed data
    print(f"Saving processed splits to {config.PROCESSED_DATA_DIR}...")
    save_processed_splits(train_data, val_data, test_data, config.PROCESSED_DATA_DIR)

    # Generate dataset report
    all_combined = laptop_records + (gold_test_records if has_gold_test else [])
    report = generate_dataset_report(
        raw_records=all_combined,
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
        output_path=config.DATASET_REPORT_PATH
    )

    print("\nDataset Summary Report:")
    print("-" * 40)
    print(f"Total raw records:           {report['total_raw_records']}")
    print(f"Valid deduplicated records:  {report['valid_deduplicated_records']}")
    print(f"Total aspect mentions:       {report['total_aspect_mentions']}")
    print(f"Unique aspect terms:         {report['unique_aspect_terms_count']}")
    print(f"Sentiment distribution:      {report['sentiment_distribution']}")
    print(f"Report saved to:             {config.DATASET_REPORT_PATH}")
    print("=" * 60)
    print("Preprocessing completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()
