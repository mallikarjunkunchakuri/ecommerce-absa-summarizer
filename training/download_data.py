"""
Dataset download script.
Acquires real SemEval-2014 Task 4 ABSA datasets and Amazon product reviews.
Saves raw assets into data/raw/ and ensures fallback sample data is ready.
"""

import sys
from pathlib import Path
import requests
from tqdm import tqdm

# Add root directory to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.data_loader import create_sample_datasets

DATASET_SOURCES = {
    "laptops_train.xml": [
        "https://raw.githubusercontent.com/YaxinCui/ABSADataset/main/SemEval2014Task4/train/laptops_train.xml",
        "https://raw.githubusercontent.com/Alex-D-Bondarenko/SemEval-2014-Task-4/master/data/Laptop_Train_v2.xml"
    ],
    "restaurants_train.xml": [
        "https://raw.githubusercontent.com/YaxinCui/ABSADataset/main/SemEval2014Task4/train/restaurants_train.xml"
    ],
    "laptops_test_gold.seg": [
        "https://raw.githubusercontent.com/songyouwei/ABSA-PyTorch/master/datasets/semeval14/Laptops_Test_Gold.xml.seg"
    ],
    "amazon_reviews_sample.jsonl": [
        "https://huggingface.co/datasets/mteb/amazon_reviews_multi/raw/main/en/test.jsonl"
    ]
}


def download_file(urls, dest_path: Path, max_lines=None) -> bool:
    """Downloads a file trying candidates in order, with streaming and progress reporting."""
    if dest_path.exists() and dest_path.stat().st_size > 1000:
        print(f"[OK] Existing file found: {dest_path.name} ({dest_path.stat().st_size:,} bytes)")
        return True

    dest_path.parent.mkdir(parents=True, exist_ok=True)

    for url in urls:
        print(f"Downloading {dest_path.name} from {url}...")
        try:
            r = requests.get(url, stream=True, timeout=25)
            if r.status_code == 200:
                with open(dest_path, "wb") as f:
                    if max_lines and dest_path.suffix in [".jsonl", ".txt"]:
                        line_count = 0
                        for line in r.iter_lines():
                            if line:
                                f.write(line + b"\n")
                                line_count += 1
                                if line_count >= max_lines:
                                    break
                    else:
                        for chunk in r.iter_content(chunk_size=8192):
                            if chunk:
                                f.write(chunk)

                size = dest_path.stat().st_size
                print(f"[SUCCESS] Downloaded {dest_path.name}: {size:,} bytes")
                return True
            else:
                print(f"Server returned status {r.status_code} for {url}")
        except Exception as e:
            print(f"Attempt failed for {url}: {e}")

    print(f"[WARNING] Could not download {dest_path.name}. Fallback datasets will be utilized.")
    return False


def main():
    print("=" * 60)
    print("E-Commerce ABSA Dataset Acquisition")
    print("=" * 60)

    # 1. Download primary SemEval-2014 datasets
    download_file(
        DATASET_SOURCES["laptops_train.xml"],
        config.RAW_DATA_DIR / "laptops_train.xml"
    )

    download_file(
        DATASET_SOURCES["restaurants_train.xml"],
        config.RAW_DATA_DIR / "restaurants_train.xml"
    )

    download_file(
        DATASET_SOURCES["laptops_test_gold.seg"],
        config.RAW_DATA_DIR / "laptops_test_gold.seg"
    )

    # 2. Download sample e-commerce Amazon reviews (~2,000 lines for demonstration)
    download_file(
        DATASET_SOURCES["amazon_reviews_sample.jsonl"],
        config.RAW_DATA_DIR / "amazon_reviews_sample.jsonl",
        max_lines=2000
    )

    # 3. Ensure offline sample data is generated
    print("Generating local offline sample datasets in data/samples/...")
    sample_json, sample_csv = create_sample_datasets()
    print(f"[OK] Sample JSON: {sample_json}")
    print(f"[OK] Sample CSV: {sample_csv}")

    print("=" * 60)
    print("Dataset acquisition completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
