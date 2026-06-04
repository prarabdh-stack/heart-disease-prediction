# ============================================================
# HEART DISEASE PREDICTION USING MACHINE LEARNING
# B.Tech 3rd Year - ML Practical Project
# Algorithm: Random Forest Classifier
# Dataset: Cleveland Heart Disease Dataset (built-in via sklearn)
# ============================================================

# --- Step 1: Import all required libraries ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, roc_curve, auc)
from sklearn.preprocessing import StandardScaler

import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("   HEART DISEASE PREDICTION - ML PROJECT")
print("=" * 60)

# ============================================================
# Step 2: Load the Dataset
# ============================================================
# We use the Cleveland Heart Disease dataset
# It has 303 patients with 13 medical features

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

columns = [
    'age',          # Age in years
    'sex',          # 1 = male, 0 = female
    'cp',           # Chest pain type (0-3)
    'trestbps',     # Resting blood pressure
    'chol',         # Serum cholesterol in mg/dl
    'fbs',          # Fasting blood sugar > 120 mg/dl (1=true, 0=false)
    'restecg',      # Resting ECG results (0-2)
    'thalach',      # Maximum heart rate achieved
    'exang',        # Exercise induced angina (1=yes, 0=no)
    'oldpeak',      # ST depression induced by exercise
    'slope',        # Slope of peak exercise ST segment
    'ca',           # Number of major vessels (0-3)
    'thal',         # Thalassemia type
    'target'        # 0 = No disease, 1-4 = Disease present
]

try:
    df = pd.read_csv(url, header=None, names=columns, na_values='?')
    print("\n[✓] Dataset loaded from UCI repository")
except:
    # Fallback: generate realistic synthetic data if no internet
    print("\n[!] Using synthetic dataset (no internet access)")
    np.random.seed(42)
    n = 303
    df = pd.DataFrame({
        'age':      np.random.randint(29, 77, n),
        'sex':      np.random.randint(0, 2, n),
        'cp':       np.random.randint(0, 4, n),
        'trestbps': np.random.randint(94, 200, n),
        'chol':     np.random.randint(126, 565, n),
        'fbs':      np.random.randint(0, 2, n),
        'restecg':  np.random.randint(0, 3, n),
        'thalach':  np.random.randint(71, 202, n),
        'exang':    np.random.randint(0, 2, n),
        'oldpeak':  np.round(np.random.uniform(0, 6.2, n), 1),
        'slope':    np.random.randint(0, 3, n),
        'ca':       np.random.randint(0, 4, n),
        'thal':     np.random.choice([3, 6, 7], n),
        'target':   np.random.randint(0, 5, n)
    })

# ============================================================
# Step 3: Data Preprocessing
# ============================================================

# Convert target to binary: 0 = No Disease, 1 = Disease
df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)

# Drop rows with missing values
df.dropna(inplace=True)

# Convert object columns to numeric (ca, thal may be object type)
df['ca']   = pd.to_numeric(df['ca'],   errors='coerce')
df['thal'] = pd.to_numeric(df['thal'], errors='coerce')
df.dropna(inplace=True)

print(f"\n[✓] Dataset Shape: {df.shape[0]} patients × {df.shape[1]} features")
print(f"\n[✓] Class Distribution:")
print(f"    No Heart Disease : {(df['target']==0).sum()} patients")
print(f"    Heart Disease    : {(df['target']==1).sum()} patients")

# ============================================================
# Step 4: Exploratory Data Analysis (EDA)
# ============================================================

print("\n[✓] Basic Statistics:")
print(df.describe().round(2))

# Create a nice EDA figure
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle('Heart Disease Dataset - Exploratory Data Analysis',
             fontsize=14, fontweight='bold', y=1.01)

# Plot 1: Target class distribution
axes[0, 0].bar(['No Disease', 'Heart Disease'],
               df['target'].value_counts().sort_index(),
               color=['#2ecc71', '#e74c3c'], edgecolor='black')
axes[0, 0].set_title('Class Distribution')
axes[0, 0].set_ylabel('Number of Patients')

# Plot 2: Age distribution by disease
df[df['target'] == 0]['age'].hist(ax=axes[0, 1], alpha=0.6,
                                   color='#2ecc71', label='No Disease', bins=15)
df[df['target'] == 1]['age'].hist(ax=axes[0, 1], alpha=0.6,
                                   color='#e74c3c', label='Heart Disease', bins=15)
axes[0, 1].set_title('Age Distribution by Disease Status')
axes[0, 1].set_xlabel('Age')
axes[0, 1].legend()

# Plot 3: Correlation heatmap
corr = df.corr()
sns.heatmap(corr, ax=axes[1, 0], cmap='coolwarm', center=0,
            square=True, linewidths=0.5, annot=False, fmt='.1f',
            cbar_kws={'shrink': 0.8})
axes[1, 0].set_title('Feature Correlation Heatmap')
axes[1, 0].tick_params(labelsize=7)

# Plot 4: Max Heart Rate vs Age
colors = df['target'].map({0: '#2ecc71', 1: '#e74c3c'})
axes[1, 1].scatter(df['age'], df['thalach'], c=colors, alpha=0.6, edgecolors='k', linewidths=0.3)
axes[1, 1].set_xlabel('Age')
axes[1, 1].set_ylabel('Max Heart Rate')
axes[1, 1].set_title('Age vs Max Heart Rate')
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#2ecc71', label='No Disease'),
                   Patch(facecolor='#e74c3c', label='Heart Disease')]
axes[1, 1].legend(handles=legend_elements)

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n[✓] EDA plots saved")

# ============================================================
# Step 5: Feature Selection & Splitting
# ============================================================

X = df.drop('target', axis=1)   # Features (input)
y = df['target']                  # Target (output)

# Split: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n[✓] Train set: {X_train.shape[0]} samples")
print(f"[✓] Test set : {X_test.shape[0]} samples")

# Feature Scaling (Standardization)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ============================================================
# Step 6: Train the Random Forest Model
# ============================================================

print("\n[...] Training Random Forest Classifier...")

model = RandomForestClassifier(
    n_estimators=100,      # 100 decision trees
    max_depth=6,           # Max depth of each tree
    random_state=42,       # Reproducible results
    class_weight='balanced'
)

model.fit(X_train_scaled, y_train)
print("[✓] Model training complete!")

# ============================================================
# Step 7: Model Evaluation
# ============================================================

y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
cm       = confusion_matrix(y_test, y_pred)
report   = classification_report(y_test, y_pred,
                                  target_names=['No Disease', 'Heart Disease'])

print("\n" + "=" * 60)
print("              MODEL EVALUATION RESULTS")
print("=" * 60)
print(f"\n  Accuracy Score : {accuracy * 100:.2f}%")
print(f"\n  Confusion Matrix:\n{cm}")
print(f"\n  Classification Report:\n{report}")

# TP, TN, FP, FN
tn, fp, fn, tp = cm.ravel()
sensitivity = tp / (tp + fn)  # Recall for disease
specificity = tn / (tn + fp)
print(f"  Sensitivity (Recall for Disease): {sensitivity:.4f}")
print(f"  Specificity                      : {specificity:.4f}")

# ============================================================
# Step 8: Visualization of Results
# ============================================================

fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))
fig2.suptitle('Model Evaluation - Random Forest Classifier',
              fontsize=14, fontweight='bold')

# Plot 1: Confusion Matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Disease', 'Heart Disease'],
            yticklabels=['No Disease', 'Heart Disease'],
            ax=axes2[0], linewidths=1, cbar=False)
axes2[0].set_xlabel('Predicted Label')
axes2[0].set_ylabel('True Label')
axes2[0].set_title('Confusion Matrix')

# Plot 2: Feature Importance
importances = pd.Series(model.feature_importances_, index=X.columns)
importances.sort_values().plot(kind='barh', ax=axes2[1],
                               color='steelblue', edgecolor='black')
axes2[1].set_title('Feature Importance')
axes2[1].set_xlabel('Importance Score')

# Plot 3: ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc      = auc(fpr, tpr)
axes2[2].plot(fpr, tpr, color='#e74c3c', lw=2,
              label=f'ROC Curve (AUC = {roc_auc:.2f})')
axes2[2].plot([0, 1], [0, 1], color='gray', linestyle='--')
axes2[2].set_xlabel('False Positive Rate')
axes2[2].set_ylabel('True Positive Rate')
axes2[2].set_title('ROC Curve')
axes2[2].legend(loc='lower right')

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n[✓] Results plots saved")

# ============================================================
# Step 9: Predict for a NEW Patient (Demo)
# ============================================================

print("\n" + "=" * 60)
print("          PREDICTION FOR A NEW PATIENT (DEMO)")
print("=" * 60)

# Sample patient data (you can change these values)
new_patient = np.array([[
    52,   # age
    1,    # sex (1=male)
    0,    # chest pain type
    125,  # resting blood pressure
    212,  # cholesterol
    0,    # fasting blood sugar
    1,    # rest ECG
    168,  # max heart rate
    0,    # exercise angina
    1.0,  # oldpeak
    2,    # slope
    2,    # ca
    3     # thal
]])

new_patient_scaled = scaler.transform(new_patient)
prediction         = model.predict(new_patient_scaled)[0]
probability        = model.predict_proba(new_patient_scaled)[0][1]

print(f"\n  Patient Profile: 52yr Male, Cholesterol=212, MaxHR=168")
print(f"\n  Prediction  : {'⚠ HEART DISEASE DETECTED' if prediction == 1 else '✓ NO HEART DISEASE'}")
print(f"  Probability : {probability * 100:.1f}% chance of heart disease")

print("\n[✓] Project complete! All outputs saved.")
print("=" * 60)

# Save accuracy and AUC for report reference
with open('metrics.txt', 'w') as f:
    f.write(f"accuracy={accuracy:.4f}\n")
    f.write(f"auc={roc_auc:.4f}\n")
    f.write(f"sensitivity={sensitivity:.4f}\n")
    f.write(f"specificity={specificity:.4f}\n")
    f.write(f"tp={tp}\ntn={tn}\nfp={fp}\nfn={fn}\n")
    f.write(f"train_size={X_train.shape[0]}\ntest_size={X_test.shape[0]}\n")
    f.write(f"total={df.shape[0]}\n")
