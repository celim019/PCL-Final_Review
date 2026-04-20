import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    confusion_matrix, 
    classification_report
)
from catboost import CatBoostClassifier, Pool
from imblearn.over_sampling import SMOTE

# Load dataset
data = pd.read_csv(r"C:\credit_card_fraud_dataset.csv")

# Drop unnecessary columns
data = data.drop(columns=['TransactionID', 'TransactionDate'])

# Encode categorical variables
le_location = LabelEncoder()
data['Location_Encoded'] = le_location.fit_transform(data['Location'])

le_transaction = LabelEncoder()
data['TransactionType_Encoded'] = le_transaction.fit_transform(data['TransactionType'])

# Define features and target
features = ['Amount', 'MerchantID', 'Location_Encoded', 'TransactionType_Encoded']
X = data[features]
y = data['IsFraud']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, train_size=0.8, random_state=42, stratify=y
)

# Print class imbalance before SMOTE
print("Class distribution before SMOTE:")
print(y_train.value_counts())

# Handle class imbalance using SMOTE
smote = SMOTE(sampling_strategy=0.2, random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# Print class imbalance after SMOTE
print("Class distribution after SMOTE:")
print(pd.Series(y_train_resampled).value_counts())

# Prepare CatBoost Pool
train_pool = Pool(X_train_resampled, y_train_resampled, cat_features=[1, 2, 3])
test_pool = Pool(X_test, y_test, cat_features=[1, 2, 3])

# Train CatBoost Classifier
model = CatBoostClassifier(
    iterations=1000, learning_rate=0.05, depth=7,
    loss_function='Logloss', verbose=100
)
model.fit(train_pool, eval_set=test_pool, early_stopping_rounds=100)

# Predictions
y_pred_proba = model.predict_proba(X_test)[:, 1]  # Get fraud probabilities
optimal_threshold = 0.5  # Can be tuned
y_pred = (y_pred_proba > optimal_threshold).astype(int)

# Evaluation Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=1)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

# Class-wise Accuracy Calculation
class_accuracy = cm.diagonal() / cm.sum(axis=1, where=(cm.sum(axis=1) != 0))
non_fraud_accuracy = class_accuracy[0]
fraud_accuracy = class_accuracy[1]

print(f"Overall Accuracy: {accuracy:.4f}")
print(f"Non-Fraud Accuracy: {non_fraud_accuracy:.4f}")
print(f"Fraud Accuracy: {fraud_accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print("Confusion Matrix:")
print(cm)
print("Classification Report:")
print(classification_report(y_test, y_pred))

# --- New Plot: Prediction Probability Distribution ---
plt.figure(figsize=(10, 6))
sns.histplot(y_pred_proba[y_test == 0], color='blue', label='Not Fraud', bins=50, kde=True)
sns.histplot(y_pred_proba[y_test == 1], color='red', label='Fraud', bins=50, kde=True)
plt.title('Prediction Probability Distribution')
plt.xlabel('Predicted Probability of Fraud')
plt.ylabel('Frequency')
plt.legend()
plt.show()

# Confusion Matrix Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Fraud', 'Fraud'], yticklabels=['Not Fraud', 'Fraud'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# Feature Importance
feature_importance = model.get_feature_importance(train_pool)
feature_names = features

plt.figure(figsize=(10, 6))
feature_imp_df = pd.DataFrame({'feature': feature_names, 'importance': feature_importance}).sort_values('importance', ascending=False)
sns.barplot(x='importance', y='feature', data=feature_imp_df)
plt.title('Feature Importance')
plt.xlabel('Importance')
plt.ylabel('Features')
plt.show()
