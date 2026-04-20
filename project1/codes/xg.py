import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, roc_auc_score, precision_recall_curve, auc
from imblearn.over_sampling import BorderlineSMOTE
import time
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
data = pd.read_csv(r"C:\credit_card_fraud_dataset.csv")
print("Total transactions in the dataset:", data.shape[0])
print("Dataset columns:", list(data.columns))

# Handle missing 'Class' column
if 'Class' not in data.columns:
    print("Warning: 'Class' column not found. Using 'IsFraud' instead.")
    if 'IsFraud' in data.columns:
        data.rename(columns={'IsFraud': 'Class'}, inplace=True)
    else:
        raise ValueError("Error: Neither 'Class' nor 'IsFraud' found in dataset. Please check column names.")

# Handle missing values
numeric_cols = data.select_dtypes(include=np.number).columns
data[numeric_cols] = data[numeric_cols].fillna(data[numeric_cols].median())

# Label Encoding
label_encoders = {}
for col in data.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col].astype(str))
    label_encoders[col] = le

# Split features and target
X = data.drop(columns=['Class'])
y = data['Class']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardization
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

# Apply Borderline SMOTE
sm = BorderlineSMOTE(sampling_strategy=0.5, random_state=42, kind='borderline-1')
X_resampled, y_resampled = sm.fit_resample(X_train_scaled, y_train)

# Show class distribution
print("\nClass distribution before SMOTE:\n", y_train.value_counts())
print("\nClass distribution after SMOTE:\n", pd.Series(y_resampled).value_counts())

# Hyperparameter tuning
param_grid = {
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 4, 5],
    'n_estimators': [100, 200, 500],
}

best_accuracy = 0
best_params = {}

for learning_rate in param_grid['learning_rate']:
    for max_depth in param_grid['max_depth']:
        for n_estimators in param_grid['n_estimators']:
            model = xgb.XGBClassifier(
                eval_metric='logloss',
                learning_rate=learning_rate,
                max_depth=max_depth,
                n_estimators=n_estimators
            )
            model.fit(X_resampled, y_resampled)

            y_pred = model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            print(f"LR: {learning_rate}, Depth: {max_depth}, Estimators: {n_estimators}, Acc: {accuracy:.4f}")

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_params = {
                    'learning_rate': learning_rate,
                    'max_depth': max_depth,
                    'n_estimators': n_estimators
                }

# Training final
final_model = xgb.XGBClassifier(eval_metric='logloss', **best_params)
final_model.fit(X_resampled, y_resampled)


y_pred_final = final_model.predict(X_test_scaled)
y_pred_proba = final_model.predict_proba(X_test_scaled)[:, 1]

# Evaluation
print("\nFinal Model Accuracy:", accuracy_score(y_test, y_pred_final))
print("Classification Report:\n", classification_report(y_test, y_pred_final))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_final)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Legit', 'Fraud'], yticklabels=['Legit', 'Fraud'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# Histogram 
plt.figure(figsize=(7, 4))
sns.histplot(y_pred_proba, bins=50, kde=True, color='teal')
plt.title("Histogram of Predicted Probabilities (Fraud Class)")
plt.xlabel("Predicted Probability")
plt.ylabel("Frequency")
plt.grid(True)
plt.show()

