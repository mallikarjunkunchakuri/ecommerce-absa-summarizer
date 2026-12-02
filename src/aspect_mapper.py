"""
Aspect Category Mapper module (Model C).
Maps extracted fine-grained terms (e.g. 'lithium pack', 'retina monitor', 'intel cpu')
to canonical aspect categories (e.g. Battery, Display, Performance, Price).
Extensible via JSON configuration or runtime registration.
"""

from typing import Dict, List, Optional
from pathlib import Path
import json
import re
import config


class AspectCategoryMapper:
    """
    Categorizes fine-grained aspect phrases into high-level e-commerce dimensions.
    Configurable via dictionary, JSON file, or runtime updates.
    """

    def __init__(self, categories_dict: Optional[Dict[str, List[str]]] = None):
        if categories_dict:
            self.categories = {cat: [k.lower() for k in kw] for cat, kw in categories_dict.items()}
        else:
            self.categories = {
                cat: [k.lower() for k in kw]
                for cat, kw in config.ASPECT_CATEGORIES.items()
            }

    def map_aspect(self, term: str) -> str:
        """
        Maps an aspect term to its most appropriate canonical category.
        If no category matches, returns 'General'.
        """
        if not term or not isinstance(term, str):
            return "General"

        norm_term = term.strip().lower()
        words = set(re.findall(r"\w+", norm_term))

        # 1. Exact match with any category keyword
        for cat, keywords in self.categories.items():
            for kw in keywords:
                if norm_term == kw:
                    return cat

        # 2. Keyword substring or contained in aspect term
        for cat, keywords in self.categories.items():
            for kw in keywords:
                if kw in norm_term or norm_term in kw:
                    return cat

        # 3. Word token intersection
        best_cat = None
        max_overlap = 0
        for cat, keywords in self.categories.items():
            for kw in keywords:
                kw_words = set(re.findall(r"\w+", kw))
                overlap = len(words.intersection(kw_words))
                if overlap > max_overlap:
                    max_overlap = overlap
                    best_cat = cat

        if best_cat and max_overlap > 0:
            return best_cat

        return "General"

    def add_category(self, category_name: str, keywords: List[str]):
        """Adds or updates a category definition with keywords."""
        category_name = category_name.strip()
        cleaned_kw = [k.strip().lower() for k in keywords if k.strip()]
        if category_name in self.categories:
            self.categories[category_name] = sorted(list(set(self.categories[category_name] + cleaned_kw)))
        else:
            self.categories[category_name] = cleaned_kw

    def get_all_categories(self) -> List[str]:
        """Returns list of currently configured aspect categories."""
        return sorted(list(self.categories.keys()))

    def save_to_file(self, filepath: Path):
        """Saves current category mapping to a JSON file."""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.categories, f, indent=2)

    def load_from_file(self, filepath: Path):
        """Loads categories from a JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            loaded = json.load(f)
            self.categories = {cat: [k.lower() for k in kw] for cat, kw in loaded.items()}


# Global singleton instance
default_aspect_mapper = AspectCategoryMapper()
