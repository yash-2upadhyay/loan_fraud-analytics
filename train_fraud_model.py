import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score
import joblib

df = pd.read_csv("data/transactions_sample.csv")
X = df.drop(columns=["fraud"])
y = df["fraud"]
features = X.columns.tolist()

pipe = Pipeline([
    ("prep", ColumnTransformer([("num", StandardScaler(), features)], remainder="drop")),
    ("rf", RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42))
])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
pipe.fit(Xtr, ytr)
proba = pipe.predict_proba(Xte)[:,1]
auc = roc_auc_score(yte, proba)
f1 = f1_score(yte, (proba>=0.5).astype(int))

joblib.dump({"pipeline": pipe, "features": features, "metrics": {"auc": float(auc), "f1": float(f1)}}, "models/fraud_rf.pkl")
print({"auc": auc, "f1": f1})
