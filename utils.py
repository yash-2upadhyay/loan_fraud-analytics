import joblib
import numpy as np

def load_model(path: str):
    bundle = joblib.load(path)
    return bundle["pipeline"], bundle.get("features", []), bundle.get("metrics", {})

def feature_contribution(model, X_row, feature_names):
    # For RandomForest-like models, approximate with feature_importances_
    try:
        importances = model.named_steps["rf"].feature_importances_
        pairs = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
        return pairs[:5]
    except Exception:
        return []
