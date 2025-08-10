import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, roc_curve, classification_report

import shap
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# Load and preprocess data
data = pd.read_csv('heart.csv')
target = 'HeartDisease'

X = data.drop(columns=[target])
y = data[target]

# One-hot encode categorical features
X = pd.get_dummies(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

##########################
# Step 1: Hyperparameter tuning for base models

print("Tuning Logistic Regression...")
param_grid_lr = {
    'C': [0.01, 0.1, 1, 10],
    'solver': ['lbfgs', 'liblinear'],
    'max_iter': [1000]
}
grid_lr = GridSearchCV(LogisticRegression(), param_grid_lr, cv=5, scoring='roc_auc')
grid_lr.fit(X_train_scaled, y_train)
print(f"Best LR params: {grid_lr.best_params_}")

print("Tuning Random Forest...")
param_grid_rf = {
    'n_estimators': [100, 200],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'random_state': [42]
}
grid_rf = GridSearchCV(RandomForestClassifier(), param_grid_rf, cv=5, scoring='roc_auc', n_jobs=-1)
grid_rf.fit(X_train_scaled, y_train)
print(f"Best RF params: {grid_rf.best_params_}")

print("Tuning LightGBM...")
param_grid_lgbm = {
    'num_leaves': [31, 50],
    'learning_rate': [0.01, 0.05],
    'n_estimators': [100, 200],
    'random_state': [42]
}
grid_lgbm = GridSearchCV(LGBMClassifier(), param_grid_lgbm, cv=5, scoring='roc_auc', n_jobs=-1)
grid_lgbm.fit(X_train_scaled, y_train)
print(f"Best LGBM params: {grid_lgbm.best_params_}")

# Use best estimators
lr = grid_lr.best_estimator_
rf = grid_rf.best_estimator_
lgbm = grid_lgbm.best_estimator_

##########################
# Step 2: Generate meta features using cross_val_predict with predict_proba

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
meta_train = np.zeros((X_train.shape[0], 3))

meta_train[:, 0] = cross_val_predict(lr, X_train_scaled, y_train, cv=cv, method='predict_proba')[:, 1]
meta_train[:, 1] = cross_val_predict(rf, X_train_scaled, y_train, cv=cv, method='predict_proba')[:, 1]
meta_train[:, 2] = cross_val_predict(lgbm, X_train_scaled, y_train, cv=cv, method='predict_proba')[:, 1]

# Fit base models on entire training data
lr.fit(X_train_scaled, y_train)
rf.fit(X_train_scaled, y_train)
lgbm.fit(X_train_scaled, y_train)

meta_test = np.column_stack([
    lr.predict_proba(X_test_scaled)[:, 1],
    rf.predict_proba(X_test_scaled)[:, 1],
    lgbm.predict_proba(X_test_scaled)[:, 1]
])

##########################
# Step 3: Build and train improved meta-model (neural network)

meta_model = Sequential([
    Dense(32, activation='relu', input_shape=(3,)),
    Dropout(0.4),
    Dense(16, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])

meta_model.compile(optimizer=Adam(learning_rate=0.005), loss='binary_crossentropy', metrics=['accuracy'])

early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

meta_model.fit(
    meta_train, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=16,
    callbacks=[early_stop],
    verbose=1
)

meta_model.save('meta_learner_tuned.h5')
print("Saved tuned meta-model as 'meta_learner_tuned.h5'")

##########################
# Step 4: Evaluate

y_pred_prob = meta_model.predict(meta_test).flatten()
y_pred = (y_pred_prob > 0.5).astype(int)

acc = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_prob)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=['No Disease', 'Disease'])

print(f"Accuracy: {acc:.4f}")
print(f"AUC Score: {roc_auc:.4f}")
print("Classification Report:\n", report)
print("Confusion Matrix:\n", cm)

# Plot Confusion Matrix
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Disease', 'Disease'], yticklabels=['No Disease', 'Disease'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# Plot ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
plt.figure(figsize=(6,4))
plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.4f}')
plt.plot([0,1], [0,1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.grid(True)
plt.show()

##########################
# Step 5: SHAP explainability for meta-model predictions

print("Calculating SHAP values for meta-model...")

# SHAP needs a function that takes numpy input and outputs prediction probabilities
def meta_model_predict(data):
    return meta_model.predict(data).flatten()

# Create SHAP explainer for meta-model
explainer = shap.KernelExplainer(meta_model_predict, meta_train[:100])  # Use a small background sample for speed

shap_values = explainer.shap_values(meta_test[:20])  # explain first 20 test samples

# Plot SHAP summary for meta-features
shap.summary_plot(shap_values, meta_test[:20], feature_names=['LogReg', 'RandomForest', 'LightGBM'])


import joblib

# Save your models and scaler
joblib.dump(scaler, 'scaler.save')
joblib.dump(lr, 'lr_model.pkl')
joblib.dump(rf, 'rf_model.pkl')
joblib.dump(lgbm, 'lgbm_model.pkl')
joblib.dump(meta_model, 'meta_model_tuned.pkl')
