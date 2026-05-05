# AllerCheck - AI Model Training from Dataset

import os
import re
import json
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score

DATASET_DIR = Path(__file__).parent / 'dataset'
MODEL_DIR = Path(__file__).parent / 'model'
MODEL_PATH = MODEL_DIR / 'allergen_model.pkl'
VECTORIZER_PATH = MODEL_DIR / 'vectorizer.pkl'
ALLERGEN_MAP_PATH = MODEL_DIR / 'allergen_mapping.json'

STANDARD_ALLERGENS = [
    'Peanuts', 'Milk', 'Eggs', 'Fish', 'Nuts', 'Wheat', 'Soy', 'Sesame',
    'Tree Nuts', 'Dairy', 'Gluten', 'Celery', 'Sulphites', 'Crustaceans',
    'Molluscs', 'Mustard', 'Lupin'
]

ALLERGEN_NORMALIZE = {
    'dairy': 'Milk', 'milk': 'Milk', 'cheese': 'Milk', 'cream': 'Milk',
    'whey': 'Milk', 'butter': 'Milk', 'yogurt': 'Milk', 'lactose': 'Milk',
    'eggs': 'Eggs', 'egg': 'Eggs',
    'peanuts': 'Peanuts', 'peanut': 'Peanuts',
    'tree nuts': 'Nuts', 'nuts': 'Nuts', 'almonds': 'Nuts', 'walnuts': 'Nuts',
    'cashews': 'Nuts', 'pecans': 'Nuts', 'pistachios': 'Nuts', 'hazelnuts': 'Nuts',
    'wheat': 'Wheat', 'gluten': 'Wheat', 'flour': 'Wheat', 'barley': 'Wheat',
    'rye': 'Wheat',
    'soy': 'Soy', 'soybeans': 'Soy', 'soya': 'Soy',
    'sesame': 'Sesame', 'tahini': 'Sesame',
    'fish': 'Fish', 'anchovies': 'Fish', 'salmon': 'Fish', 'tuna': 'Fish',
    'shellfish': 'Fish', 'crustaceans': 'Fish', 'molluscs': 'Fish',
    'celery': 'Celery',
    'sulphites': 'Sulphites', 'sulphur dioxide': 'Sulphites', 'sulphites': 'Sulphites',
    'mustard': 'Mustard',
    'lupin': 'Lupin',
}


def parse_allergens(raw):
    if pd.isna(raw) or raw == '[]' or raw == '':
        return []
    try:
        raw_str = str(raw).strip()
        if raw_str.startswith('['):
            items = re.findall(r"['\"]([^'\"]+)['\"]", raw_str)
        else:
            items = [x.strip() for x in raw_str.split(',') if x.strip()]
        result = set()
        for item in items:
            item_lower = item.lower().strip()
            if item_lower in ALLERGEN_NORMALIZE:
                result.add(ALLERGEN_NORMALIZE[item_lower])
            else:
                for k, v in ALLERGEN_NORMALIZE.items():
                    if k in item_lower or item_lower in k:
                        result.add(v)
                if not any(k in item_lower for k in ALLERGEN_NORMALIZE):
                    if 'almond' in item_lower or 'nut' in item_lower:
                        result.add('Nuts')
                    elif 'peanut' in item_lower:
                        result.add('Peanuts')
                    elif 'wheat' in item_lower or 'flour' in item_lower or 'gluten' in item_lower:
                        result.add('Wheat')
                    elif 'milk' in item_lower or 'cheese' in item_lower or 'dairy' in item_lower:
                        result.add('Milk')
                    elif 'egg' in item_lower:
                        result.add('Eggs')
                    elif 'fish' in item_lower or 'anchovy' in item_lower:
                        result.add('Fish')
                    elif 'soy' in item_lower:
                        result.add('Soy')
                    elif 'sesame' in item_lower:
                        result.add('Sesame')
                    elif 'celery' in item_lower:
                        result.add('Celery')
                    elif 'sulph' in item_lower:
                        result.add('Sulphites')
        return list(result)
    except Exception:
        return []


def load_products_dataset():
    paths = [
        DATASET_DIR / 'Allergen_Status_of_Food_Products.csv',
        DATASET_DIR / 'food_ingredients_and_allergens.csv'
    ]
    texts = []
    labels = []
    for path in paths:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        for _, row in df.iterrows():
            parts = []
            for col in ['Food Product', 'Main Ingredient', 'Sweetener', 'Fat/Oil', 'Seasoning']:
                if col in df.columns:
                    val = row.get(col, '')
                    if pd.notna(val) and str(val).strip() and str(val) != 'None':
                        parts.append(str(val))
            text = ' '.join(parts) if parts else ''
            raw_allergens = row.get('Allergens', '')
            allergens = parse_allergens(raw_allergens)
            if text and allergens:
                texts.append(text)
                labels.append(allergens)
    return texts, labels


def load_allergies_10k():
    path = DATASET_DIR / 'allergies_10k.csv'
    if not path.exists():
        return [], []
    df = pd.read_csv(path)
    texts = []
    labels = []
    for _, row in df.iterrows():
        ing = str(row.get('ingredient', '')).strip()
        if not ing or len(ing) < 3:
            continue
        raw_allergens = row.get('allergens', '[]')
        allergens = parse_allergens(raw_allergens)
        if allergens:
            texts.append(ing)
            labels.append(allergens)
    return texts, labels


def build_multilabel_data(texts, labels):
    all_allergens = set()
    for L in labels:
        all_allergens.update(L)
    all_allergens = sorted(all_allergens)
    X = []
    y = []
    for t, lbls in zip(texts, labels):
        X.append(t)
        vec = [1 if a in lbls else 0 for a in all_allergens]
        y.append(vec)
    return X, np.array(y), all_allergens


def train():
    print("Loading datasets...")
    t1, l1 = load_products_dataset()
    t2, l2 = load_allergies_10k()
    texts = t1 + t2
    labels = l1 + l2
    if not texts:
        raise FileNotFoundError("No data found in dataset folder. Check dataset/*.csv files.")
    print(f"Loaded {len(texts)} samples with allergen labels")
    X, y, allergen_classes = build_multilabel_data(texts, labels)
    print(f"Allergen classes: {allergen_classes}")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
    print("Training TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 3), min_df=2, stop_words='english')
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    print("Training OneVsRestClassifier (LogisticRegression)...")
    clf = OneVsRestClassifier(LogisticRegression(max_iter=500, C=0.5, random_state=42))
    clf.fit(X_train_vec, y_train)
    y_pred = clf.predict(X_test_vec)
    f1 = f1_score(y_test, y_pred, average='micro')
    print(f"Micro F1 on test set: {f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=allergen_classes, zero_division=0))
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(clf, f)
    with open(VECTORIZER_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)
    mapping = {
        'classes': allergen_classes,
        'normalize': ALLERGEN_NORMALIZE,
        'n_samples': len(texts)
    }
    with open(ALLERGEN_MAP_PATH, 'w', encoding='utf-8') as f:
        json.dump(mapping, f, indent=2)
    print(f"Model saved to {MODEL_DIR}")
    return clf, vectorizer, allergen_classes


if __name__ == '__main__':
    train()
