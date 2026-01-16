import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# ==============================
# Load Dataset
# ==============================
df = pd.read_csv("data/credit_risk_custom_dataset.csv")

# ==============================
# Separate Features & Target
# ==============================
X = df.drop("Credit_Risk", axis=1)
y = df["Credit_Risk"]

# ==============================
# One-Hot Encoding
# ==============================
X = pd.get_dummies(X, drop_first=True)

# ==============================
# Train-Test Split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==============================
# Scaling
# ==============================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==============================
# Handle Imbalance
# ==============================
smote = SMOTE(random_state=42)
X_train_scaled, y_train = smote.fit_resample(X_train_scaled, y_train)

# ==============================
# Model
# ==============================
model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    eval_metric="logloss"
)

model.fit(X_train_scaled, y_train)

# ==============================
# Evaluation
# ==============================
print("MODEL PERFORMANCE\n")
print(classification_report(y_test, model.predict(X_test_scaled)))

# ==============================
# Save Model Bundle
# ==============================
joblib.dump(
    {
        "model": model,
        "scaler": scaler,
        "features": X.columns.tolist()
    },
    "models/credit_model.pkl"
)

print("✅ Model trained & saved as credit_model.pkl")
