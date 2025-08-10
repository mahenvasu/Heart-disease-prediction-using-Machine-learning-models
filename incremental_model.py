
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Suppress oneDNN warning

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib  # Added for saving artifacts
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, roc_curve, classification_report
from sklearn.utils.class_weight import compute_class_weight

# River imports
from river.tree import HoeffdingAdaptiveTreeClassifier
from river.compat import convert_sklearn_to_river

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import LeakyReLU

# Load and preprocess data
data = pd.read_csv('heart.csv')
target = 'HeartDisease'

X = data.drop(columns=[target])
y = data[target]

# One-hot encode categorical features
X = pd.get_dummies(X)

# Add polynomial features (degree 2)
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)
X_poly = pd.DataFrame(X_poly, columns=poly.get_feature_names_out(X.columns))

# Save expected columns
expected_cols = X_poly.columns.tolist()
joblib.dump(expected_cols, 'expected_columns.pkl')

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_poly, y, stratify=y, test_size=0.3, random_state=42
)

# Scale features for SGDClassifier
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler
joblib.dump(scaler, 'scaler.save')

##########################
# Step 1: Define Incremental Learning Base Models

sgd = SGDClassifier(loss='log_loss', max_iter=1000, tol=1e-3, alpha=0.0001, learning_rate='adaptive', eta0=0.01, random_state=42)
gnb = GaussianNB()
ht = HoeffdingAdaptiveTreeClassifier(seed=42)

# Get unique classes from y_train
classes = y_train.unique()

# Convert sklearn models to river-compatible models (unused, commented out)
# sgd_river = convert_sklearn_to_river(sgd, classes=classes)
# gnb_river = convert_sklearn_to_river(gnb, classes=classes)

##########################
# Step 2: Generate meta-features manually using StratifiedKFold

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
meta_train = np.zeros((X_train.shape[0], 3))

for train_idx, val_idx in cv.split(X_train_scaled, y_train):
    X_tr_fold, X_val_fold = X_train_scaled[train_idx], X_train_scaled[val_idx]
    y_tr_fold, y_val_fold = y_train.iloc[train_idx], y_train.iloc[val_idx]
    
    # SGD
    sgd.fit(X_tr_fold, y_tr_fold)
    meta_train[val_idx, 0] = sgd.predict_proba(X_val_fold)[:, 1]
    
    # GaussianNB
    gnb.fit(X_tr_fold, y_tr_fold)
    meta_train[val_idx, 1] = gnb.predict_proba(X_val_fold)[:, 1]
    
    # Hoeffding Adaptive Tree (River) - requires loop
    ht_fold = HoeffdingAdaptiveTreeClassifier(seed=42)
    probs_ht = []
    for xi, yi in zip(X_tr_fold, y_tr_fold):
        ht_fold.learn_one(dict(enumerate(xi)), int(yi))
    for xi in X_val_fold:
        pred = ht_fold.predict_proba_one(dict(enumerate(xi)))
        probs_ht.append(pred.get(1, 0.0))
    meta_train[val_idx, 2] = probs_ht

# Fit base models on full training set
sgd.fit(X_train_scaled, y_train)
gnb.fit(X_train_scaled, y_train)
ht = HoeffdingAdaptiveTreeClassifier(seed=42)
for xi, yi in zip(X_train_scaled, y_train):
    ht.learn_one(dict(enumerate(xi)), int(yi))

# Save base models
joblib.dump(sgd, 'sgd_model.pkl')
joblib.dump(gnb, 'gnb_model.pkl')
joblib.dump(ht, 'ht_model.pkl')

meta_test = np.zeros((X_test_scaled.shape[0], 3))
meta_test[:, 0] = sgd.predict_proba(X_test_scaled)[:, 1]
meta_test[:, 1] = gnb.predict_proba(X_test_scaled)[:, 1]
meta_test[:, 2] = [ht.predict_proba_one(dict(enumerate(xi))).get(1, 0.0) for xi in X_test_scaled]

##########################
# Step 3: Build and train meta-model (Neural Network)

meta_model = Sequential([
    Dense(128, input_shape=(3,)),
    LeakyReLU(alpha=0.001),
    Dense(64, input_shape=(3,)),
    LeakyReLU(alpha=0.01),
    Dense(32, input_shape=(3,)),
    LeakyReLU(alpha=0.01),
    Dropout(0.3),
    Dense(64),
    LeakyReLU(alpha=0.01),
    Dense(32),
    LeakyReLU(alpha=0.01),
    Dropout(0.2),
    Dense(16),
    LeakyReLU(alpha=0.01),
    Dropout(0.1),
    Dense(1, activation='sigmoid')
])

# Compute class weights
class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
class_weight_dict = dict(zip(classes, class_weights))

meta_model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)

meta_model.fit(
    meta_train, y_train,
    validation_split=0.3,
    epochs=100,
    batch_size=16,
    class_weight=class_weight_dict,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

meta_model.save('meta_learner_incremental.h5')
print("Saved incremental meta-model as 'meta_learner_incremental.h5'")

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