import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

print("Training XGBoost model...")

# Load data
heart = pd.read_csv("processed_data.csv")
y = heart["heart_disease"]
X = heart.drop(columns=["heart_disease"])

# Load preprocessor
with open('preprocessor.pkl', 'rb') as f:
    preprocessor = pickle.load(f)

# Split data first
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Transform data
X_train_processed = preprocessor.transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Apply SMOTE after preprocessing
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_processed, y_train)

# Train XGBoost
xgb_model = XGBClassifier(random_state=42, n_estimators=100, max_depth=6, learning_rate=0.1)
xgb_model.fit(X_train_balanced, y_train_balanced)

# Evaluate
y_pred = xgb_model.predict(X_test_processed)
y_pred_proba = xgb_model.predict_proba(X_test_processed)
accuracy = xgb_model.score(X_test_processed, y_test)
roc_auc = roc_auc_score(y_test, y_pred_proba[:, 1])

print("\nXGBoost Model Evaluation:")
print(classification_report(y_test, y_pred))
print(f"Accuracy: {accuracy:.4f}")
print(f"ROC AUC: {roc_auc:.4f}")

# Save model
with open('xgboost_model.pkl', 'wb') as f:
    pickle.dump(xgb_model, f)

print("\nXGBoost model saved successfully!")
