import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE  # Import SMOTE

# Load dataset
data = pd.read_csv(r"C:\credit_card_fraud_dataset.csv")
print("Total transactions in the dataset:", data.shape[0])

# Check if 'Class' column exists, otherwise rename 'IsFraud' to 'Class'
if 'Class' not in data.columns:
    print("Warning: 'Class' column not found. Using 'IsFraud' instead.")
    if 'IsFraud' in data.columns:
        data.rename(columns={'IsFraud': 'Class'}, inplace=True)
    else:
        raise ValueError("Error: Neither 'Class' nor 'IsFraud' found in dataset. Please check column names.")

print("\nTransaction class distribution:")
print(data['Class'].value_counts())

# Handle missing values
data.fillna(data.median(numeric_only=True), inplace=True)

# Encode categorical variables
label_encoders = {}
for col in data.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le

# Separate features and target
X = data.drop(columns=['Class'])  # Features
y = data['Class']  # Target

# Standardize numerical features
scaler = StandardScaler()
X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, dtype=np.float64)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Apply SMOTE to balance the dataset
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# Prepare LightGBM dataset
train_data = lgb.Dataset(X_train_resampled, label=y_train_resampled)
test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

# LightGBM parameters
params = {
    'objective': 'binary',
    'metric': ['binary_logloss', 'auc'],
    'boosting_type': 'gbdt',
    'learning_rate': 0.01,
    'num_iterations': 1000,
    'num_leaves': 64,
    'max_depth': 7,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'lambda_l2': 1.0,
    'random_state': 42,
    'verbose': -1
}

# Train model
model = lgb.train(params, train_data, valid_sets=[test_data])

# Predict
y_pred_proba = model.predict(X_test)
y_pred = (y_pred_proba > 0.5).astype(int)

# Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

# Plot Confusion Matrix
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Fraud', 'Fraud'], yticklabels=['Not Fraud', 'Fraud'])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# Plot Prediction Probability Distribution
plt.figure(figsize=(10, 6))
sns.histplot(y_pred_proba[y_test == 0], color='blue', label='Not Fraud',
             bins=50, kde=True, stat="count", element="step", fill=True, alpha=0.5)
sns.histplot(y_pred_proba[y_test == 1], color='red', label='Fraud',
             bins=50, kde=True, stat="count", element="step", fill=True, alpha=0.9)
plt.axvline(0.5, color='black', linestyle='--', label='Threshold = 0.5')
plt.title('Prediction Probability Distribution')
plt.xlabel('Predicted Probability of Fraud')
plt.ylabel('Frequency')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
