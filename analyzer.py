# AllerCheck - AI Analyzer for Food Allergen Detection

import os
import json
import pickle
from pathlib import Path

MODEL_DIR = Path(__file__).parent / 'model'
MODEL_PATH = MODEL_DIR / 'allergen_model.pkl'
VECTORIZER_PATH = MODEL_DIR / 'vectorizer.pkl'
ALLERGEN_MAP_PATH = MODEL_DIR / 'allergen_mapping.json'

APP_ALLERGENS = ['Peanuts', 'Milk', 'Eggs', 'Fish', 'Nuts', 'Wheat', 'Soy', 'Sesame']


class AllergenAnalyzer:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.classes = []
        self._loaded = False

    def load(self):
        if self._loaded:
            return True
        if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
            return False
        try:
            with open(MODEL_PATH, 'rb') as f:
                self.model = pickle.load(f)
            with open(VECTORIZER_PATH, 'rb') as f:
                self.vectorizer = pickle.load(f)
            if ALLERGEN_MAP_PATH.exists():
                with open(ALLERGEN_MAP_PATH, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.classes = data.get('classes', [])
            else:
                self.classes = []
            self._loaded = True
            return True
        except Exception as e:
            print(f"Analyzer load error: {e}")
            return False

    def analyze(self, text: str) -> list:
        if not text or not text.strip():
            return []
        if not self.load():
            return []
        try:
            X = self.vectorizer.transform([text.strip()])
            pred = self.model.predict(X)[0]
            detected = []
            for i, prob in enumerate(pred):
                if prob > 0 and i < len(self.classes):
                    cls = self.classes[i]
                    normalized = self._to_app_allergen(cls)
                    if normalized and normalized not in detected:
                        detected.append(normalized)
            return detected
        except Exception as e:
            print(f"Analyzer predict error: {e}")
            return []

    def _to_app_allergen(self, model_class: str) -> str:
        m = model_class.lower()
        mapping = {
            'milk': 'Milk', 'dairy': 'Milk',
            'eggs': 'Eggs', 'egg': 'Eggs',
            'peanuts': 'Peanuts', 'peanut': 'Peanuts',
            'nuts': 'Nuts', 'tree nuts': 'Nuts', 'almonds': 'Nuts',
            'wheat': 'Wheat', 'gluten': 'Wheat',
            'soy': 'Soy', 'soybeans': 'Soy',
            'sesame': 'Sesame',
            'fish': 'Fish',
            'celery': 'Celery',
            'sulphites': 'Sulphites',
        }
        for k, v in mapping.items():
            if k in m or m in k:
                return v
        if any(x in m for x in ['milk', 'cheese', 'cream', 'butter', 'whey']):
            return 'Milk'
        if any(x in m for x in ['nut', 'almond', 'walnut', 'cashew']):
            return 'Nuts'
        if any(x in m for x in ['wheat', 'flour', 'gluten', 'barley']):
            return 'Wheat'
        if any(x in m for x in ['soy', 'soya']):
            return 'Soy'
        return model_class if model_class in APP_ALLERGENS else None


_analyzer = None


def get_analyzer() -> AllergenAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = AllergenAnalyzer()
    return _analyzer


def analyze_product(product_name: str, ingredient_text: str = '') -> list:
    text = f"{product_name} {ingredient_text}".strip()
    return get_analyzer().analyze(text)
