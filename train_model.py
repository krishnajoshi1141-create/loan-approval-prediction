import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import pickle

# === 1. Load dataset ===
from pathlib import Path
df = pd.read_csv(Path(__file__).with_name("loan_approval_dataset.csv"))

# === 2. Define features and target ===
X = df.drop(columns=[" loan_status"])
y = df[" loan_status"]

# Encode target (Approved / Rejected)
le = LabelEncoder()
y = le.fit_transform(y)


# === 3. Preprocessing ===
num_cols = [
    " no_of_dependents", " income_annum", " loan_amount", " loan_term", " cibil_score",
    " residential_assets_value", " commercial_assets_value", " luxury_assets_value", " bank_asset_value"
]
cat_cols = [" education", " self_employed"]

numeric_transformer = Pipeline(steps=[("scaler", StandardScaler())])
categorical_transformer = Pipeline(steps=[("onehot", OneHotEncoder(drop="if_binary"))])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols)
    ]
)

# === 4. Model pipeline ===
pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("clf", RandomForestClassifier(random_state=42))
])

# === 5. Train-test split ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# === 6. GridSearch for tuning ===
param_grid = {
    "clf__n_estimators": [50, 100],
    "clf__max_depth": [None, 5, 10]
}
grid = GridSearchCV(pipe, param_grid, cv=2, scoring="accuracy")
grid.fit(X_train, y_train)

# === 7. Evaluate ===
print("Best Parameters:", grid.best_params_)
print("Train Accuracy:", grid.score(X_train, y_train))
print("Test Accuracy:", grid.score(X_test, y_test))

# === 8. Save model ===
with open("loan_model.pkl", "wb") as f:
    pickle.dump({"model": grid.best_estimator_, "label_encoder": le}, f)

print("✅ Model saved as loan_model.pkl")