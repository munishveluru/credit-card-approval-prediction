# ============================================================
# EPIC 4: MODEL BUILDING
# ============================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score, roc_auc_score
)
import joblib
import warnings

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')

# Directories
PLOT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "plots")
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ----------------------------------------------------------
# Load Preprocessed Data
# ----------------------------------------------------------
print("=" * 60)
print("LOADING PREPROCESSED DATA")
print("=" * 60)

preprocessed = joblib.load(os.path.join(MODEL_DIR, 'preprocessed_data.pkl'))
X_train = preprocessed['X_train']
X_test = preprocessed['X_test']
y_train = preprocessed['y_train']
y_test = preprocessed['y_test']
feature_names = preprocessed['feature_names']

print(f"✅ Training samples: {X_train.shape[0]:,}")
print(f"✅ Test samples:     {X_test.shape[0]:,}")
print(f"✅ Features:         {X_train.shape[1]}")

# Store results for comparison
results = {}

# Helper function to evaluate and visualize model
def evaluate_model(model, model_name, X_test, y_test, results_dict):
    """Evaluate a model and generate metrics + visualizations"""
    
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    avg_prec = average_precision_score(y_test, y_prob)
    
    # Store results
    results_dict[model_name] = {
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1-Score': f1,
        'ROC-AUC': roc_auc,
        'AUPRC': avg_prec
    }
    
    # Print metrics
    print(f"\n📊 {model_name} — Performance Metrics:")
    print(f"   Accuracy:  {acc:.4f}  ({acc*100:.2f}%)")
    print(f"   Precision: {prec:.4f}")
    print(f"   Recall:    {rec:.4f}")
    print(f"   F1-Score:  {f1:.4f}")
    print(f"   ROC-AUC:   {roc_auc:.4f}")
    print(f"   AUPRC:     {avg_prec:.4f}")
    
    # Classification Report
    print(f"\n📋 Classification Report:")
    target_names = ['Approved (0)', 'Rejected (1)']
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    
    # Confusion Matrix Heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=target_names, yticklabels=target_names)
    axes[0].set_title(f'{model_name} — Confusion Matrix', fontweight='bold')
    axes[0].set_ylabel('Actual')
    axes[0].set_xlabel('Predicted')
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[1].plot(fpr, tpr, color='#3498db', lw=2, label=f'ROC Curve (AUC = {roc_auc:.4f})')
    axes[1].plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Random Classifier')
    axes[1].fill_between(fpr, tpr, alpha=0.1, color='#3498db')
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title(f'{model_name} — ROC Curve', fontweight='bold')
    axes[1].legend(loc='lower right')
    axes[1].set_xlim([0, 1])
    axes[1].set_ylim([0, 1.05])
    
    plt.tight_layout()
    safe_name = model_name.lower().replace(' ', '_')
    plt.savefig(os.path.join(PLOT_DIR, f'12_{safe_name}_results.png'), dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✅ Saved: 12_{safe_name}_results.png")
    
    return y_pred, y_prob


# ----------------------------------------------------------
# Story 1: Logistic Regression Model
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STORY 1: LOGISTIC REGRESSION MODEL")
print("=" * 60)

lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    solver='lbfgs',
    C=1.0
)

print("\n🔧 Training Logistic Regression...")
lr_model.fit(X_train, y_train)
print("✅ Training complete!")

lr_pred, lr_prob = evaluate_model(lr_model, 'Logistic Regression', X_test, y_test, results)


# ----------------------------------------------------------
# Story 2: Random Forest Model
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STORY 2: RANDOM FOREST MODEL")
print("=" * 60)

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

print("\n🔧 Training Random Forest...")
rf_model.fit(X_train, y_train)
print("✅ Training complete!")

rf_pred, rf_prob = evaluate_model(rf_model, 'Random Forest', X_test, y_test, results)

# Feature Importance for Random Forest
print("\n📊 Random Forest — Feature Importance (Top 15):")
importance = pd.Series(rf_model.feature_importances_, index=feature_names)
importance = importance.sort_values(ascending=False)
print(importance.head(15).to_string())

fig, ax = plt.subplots(figsize=(12, 8))
top_15_imp = importance.head(15)
bars = ax.barh(range(len(top_15_imp)), top_15_imp.values,
               color=plt.cm.viridis(np.linspace(0.2, 0.9, len(top_15_imp))))
ax.set_yticks(range(len(top_15_imp)))
ax.set_yticklabels(top_15_imp.index)
ax.set_xlabel('Feature Importance')
ax.set_title('Random Forest — Top 15 Feature Importances', fontweight='bold')
ax.invert_yaxis()

for i, v in enumerate(top_15_imp.values):
    ax.text(v + 0.002, i, f'{v:.4f}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '13_rf_feature_importance.png'), dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: 13_rf_feature_importance.png")


# ----------------------------------------------------------
# Story 3: Decision Tree Model
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STORY 3: DECISION TREE MODEL")
print("=" * 60)

dt_model = DecisionTreeClassifier(
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)

print("\n🔧 Training Decision Tree...")
dt_model.fit(X_train, y_train)
print("✅ Training complete!")

dt_pred, dt_prob = evaluate_model(dt_model, 'Decision Tree', X_test, y_test, results)

# Visualize Decision Tree (limited depth for readability)
fig, ax = plt.subplots(figsize=(24, 12))
plot_tree(dt_model, max_depth=3, filled=True, feature_names=feature_names,
          class_names=['Approved', 'Rejected'], rounded=True, fontsize=8, ax=ax)
ax.set_title('Decision Tree Visualization (Max Depth = 3)', fontweight='bold', fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '14_decision_tree_visualization.png'), dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: 14_decision_tree_visualization.png")


# ----------------------------------------------------------
# Story 4: Model Comparison & Best Model Selection
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STORY 4: MODEL COMPARISON & SELECTION")
print("=" * 60)

# 4.1 Comparison Table
comparison_df = pd.DataFrame(results).T
comparison_df = comparison_df.round(4)
print("\n📊 MODEL COMPARISON TABLE:")
print("=" * 80)
print(comparison_df.to_string())
print("=" * 80)

# 4.2 Comparison Bar Charts
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC', 'AUPRC']
model_names = list(results.keys())
colors = ['#3498db', '#2ecc71', '#e74c3c']

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i, metric in enumerate(metrics):
    values = [results[m][metric] for m in model_names]
    bars = axes[i].bar(model_names, values, color=colors, edgecolor='black', linewidth=0.5)
    axes[i].set_title(metric, fontweight='bold', fontsize=13)
    axes[i].set_ylim(0, 1.1)
    axes[i].set_ylabel('Score')
    
    # Add value labels
    for bar, val in zip(bars, values):
        axes[i].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                     f'{val:.4f}', ha='center', fontweight='bold', fontsize=9)
    
    axes[i].tick_params(axis='x', labelsize=8)

plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '15_model_comparison.png'), dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: 15_model_comparison.png")

# 4.3 ROC Curves Comparison
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

models_data = [
    (lr_model, 'Logistic Regression', '#3498db'),
    (rf_model, 'Random Forest', '#2ecc71'),
    (dt_model, 'Decision Tree', '#e74c3c')
]

# ROC Curves
for model, name, color in models_data:
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc_val = auc(fpr, tpr)
    axes[0].plot(fpr, tpr, color=color, lw=2, label=f'{name} (AUC={roc_auc_val:.4f})')

axes[0].plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].set_title('ROC Curves Comparison', fontweight='bold')
axes[0].legend(loc='lower right')

# Precision-Recall Curves
for model, name, color in models_data:
    y_prob = model.predict_proba(X_test)[:, 1]
    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob)
    avg_prec = average_precision_score(y_test, y_prob)
    axes[1].plot(recall_vals, precision_vals, color=color, lw=2,
                 label=f'{name} (AUPRC={avg_prec:.4f})')

axes[1].set_xlabel('Recall')
axes[1].set_ylabel('Precision')
axes[1].set_title('Precision-Recall Curves Comparison', fontweight='bold')
axes[1].legend(loc='upper right')

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '16_roc_pr_comparison.png'), dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: 16_roc_pr_comparison.png")

# 4.4 Select Best Model
# Use F1-Score and AUPRC as primary metrics (better for imbalanced data)
print("\n🏆 BEST MODEL SELECTION:")
best_metric = 'F1-Score'
best_model_name = max(results, key=lambda x: results[x][best_metric])
print(f"   Based on {best_metric}: {best_model_name}")

best_metric2 = 'AUPRC'
best_model_name2 = max(results, key=lambda x: results[x][best_metric2])
print(f"   Based on {best_metric2}: {best_model_name2}")

# Select the model with best overall performance
# Weighted average of key metrics
for model_name in model_names:
    r = results[model_name]
    weighted_score = (r['F1-Score'] * 0.3 + r['AUPRC'] * 0.3 + 
                      r['Recall'] * 0.2 + r['Precision'] * 0.2)
    results[model_name]['Weighted_Score'] = weighted_score
    print(f"   {model_name} weighted score: {weighted_score:.4f}")

best_overall = max(results, key=lambda x: results[x]['Weighted_Score'])
print(f"\n🏆 BEST OVERALL MODEL: {best_overall}")
print(f"   Weighted Score: {results[best_overall]['Weighted_Score']:.4f}")

# 4.5 Save the best model
best_models = {
    'Logistic Regression': lr_model,
    'Random Forest': rf_model,
    'Decision Tree': dt_model
}

best_model = best_models[best_overall]
joblib.dump(best_model, os.path.join(MODEL_DIR, 'best_model.pkl'))
print(f"\n✅ Best model ({best_overall}) saved to: models/best_model.pkl")

# Also save all models for reference
for name, model in best_models.items():
    safe_name = name.lower().replace(' ', '_')
    joblib.dump(model, os.path.join(MODEL_DIR, f'{safe_name}.pkl'))
    print(f"✅ {name} saved to: models/{safe_name}.pkl")

# Save model metadata
model_metadata = {
    'best_model_name': best_overall,
    'feature_names': feature_names,
    'results': results
}
joblib.dump(model_metadata, os.path.join(MODEL_DIR, 'model_metadata.pkl'))
print(f"✅ Model metadata saved to: models/model_metadata.pkl")

# ----------------------------------------------------------
# Summary
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("✅ EPIC 4 COMPLETE: MODEL BUILDING")
print("=" * 60)
print(f"""
FINAL MODEL COMPARISON:
{comparison_df.to_string()}

🏆 BEST MODEL: {best_overall}
   - Accuracy:  {results[best_overall]['Accuracy']:.4f}
   - Precision: {results[best_overall]['Precision']:.4f}
   - Recall:    {results[best_overall]['Recall']:.4f}
   - F1-Score:  {results[best_overall]['F1-Score']:.4f}
   - ROC-AUC:   {results[best_overall]['ROC-AUC']:.4f}
   - AUPRC:     {results[best_overall]['AUPRC']:.4f}

All models and plots saved to 'models/' and 'plots/' directories.
""")
