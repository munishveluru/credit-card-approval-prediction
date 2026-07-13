# ============================================================
# EPIC 3: DATA PRE-PROCESSING
# ============================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib
import warnings

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')

# Create directories
PLOT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "plots")
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Load dataset
DATA_FILE = os.path.join(DATA_DIR, "creditcard.csv")
df = pd.read_csv(DATA_FILE)
print(f"✅ Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")

# ----------------------------------------------------------
# Story 1: Drop Duplicate Features
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STORY 1: DROP DUPLICATE FEATURES")
print("=" * 60)

# Check for duplicate rows
duplicate_count = df.duplicated().sum()
print(f"\n🔍 Duplicate rows found: {duplicate_count}")

if duplicate_count > 0:
    print(f"   Removing {duplicate_count} duplicate rows...")
    df_before = len(df)
    df = df.drop_duplicates()
    df_after = len(df)
    print(f"   Before: {df_before:,} rows")
    print(f"   After:  {df_after:,} rows")
    print(f"   Removed: {df_before - df_after:,} rows")
else:
    print("   ✅ No duplicate rows found!")

# Check for duplicate columns
print(f"\n🔍 Checking for duplicate columns...")
duplicate_cols = []
for i in range(len(df.columns)):
    for j in range(i + 1, len(df.columns)):
        if df.iloc[:, i].equals(df.iloc[:, j]):
            duplicate_cols.append((df.columns[i], df.columns[j]))

if duplicate_cols:
    print(f"   Found duplicate column pairs: {duplicate_cols}")
    for col1, col2 in duplicate_cols:
        df = df.drop(columns=[col2])
        print(f"   Dropped: {col2}")
else:
    print("   ✅ No duplicate columns found!")

print(f"\n📊 Shape after duplicate removal: {df.shape}")

# ----------------------------------------------------------
# Story 2: Handling Missing Values
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STORY 2: HANDLING MISSING VALUES")
print("=" * 60)

# Check for missing values
missing_values = df.isnull().sum()
total_missing = missing_values.sum()

print(f"\n🔍 Total missing values: {total_missing}")
print(f"\n📋 Missing values per column:")

if total_missing > 0:
    missing_cols = missing_values[missing_values > 0]
    for col, count in missing_cols.items():
        pct = count / len(df) * 100
        print(f"   {col}: {count} ({pct:.2f}%)")
    
    # Handle missing values based on data type
    for col in missing_cols.index:
        if df[col].dtype in ['float64', 'int64']:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"   ✅ Filled {col} with median: {median_val}")
        else:
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            print(f"   ✅ Filled {col} with mode: {mode_val}")
    
    print(f"\n   Remaining missing values: {df.isnull().sum().sum()}")
else:
    print("   ✅ No missing values found in the dataset!")

# Verify completeness
print(f"\n🎯 Dataset completeness: {(1 - df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100:.2f}%")

# ----------------------------------------------------------
# Story 3: Data Cleaning and Merging
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STORY 3: DATA CLEANING AND MERGING")
print("=" * 60)

# 3.1 Handle the 'Time' column
print("\n🔧 Handling 'Time' column:")
print(f"   Time range: {df['Time'].min()} to {df['Time'].max()} seconds")
print(f"   Converting to hours for better interpretability...")
df['Hour'] = (df['Time'] / 3600).astype(int) % 24
print(f"   Created 'Hour' feature (0-23)")

# Drop original Time column
df = df.drop(columns=['Time'])
print("   Dropped original 'Time' column")

# 3.2 Handle outliers in 'Amount'
print("\n🔧 Handling outliers in 'Amount':")
Q1 = df['Amount'].quantile(0.25)
Q3 = df['Amount'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outlier_count = ((df['Amount'] < lower_bound) | (df['Amount'] > upper_bound)).sum()
print(f"   Q1: {Q1:.2f}, Q3: {Q3:.2f}, IQR: {IQR:.2f}")
print(f"   Lower bound: {lower_bound:.2f}, Upper bound: {upper_bound:.2f}")
print(f"   Outliers detected: {outlier_count:,}")
print("   Note: Keeping outliers but scaling will handle them (using RobustScaler)")

# 3.3 Verify data types
print("\n🔧 Verifying data types:")
print(f"   All numeric: {all(df.dtypes.apply(lambda x: np.issubdtype(x, np.number)))}")
print(f"   Final columns: {list(df.columns)}")
print(f"   Shape: {df.shape}")

# ----------------------------------------------------------
# Story 4: Feature Engineering
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STORY 4: FEATURE ENGINEERING")
print("=" * 60)

# 4.1 Scale 'Amount' using RobustScaler (handles outliers better)
print("\n🔧 Scaling 'Amount' with RobustScaler:")
robust_scaler = RobustScaler()
df['Amount_Scaled'] = robust_scaler.fit_transform(df[['Amount']])
print(f"   Original Amount - Mean: {df['Amount'].mean():.2f}, Std: {df['Amount'].std():.2f}")
print(f"   Scaled Amount  - Mean: {df['Amount_Scaled'].mean():.4f}, Std: {df['Amount_Scaled'].std():.4f}")

# Drop original Amount, keep scaled version
df = df.drop(columns=['Amount'])
df = df.rename(columns={'Amount_Scaled': 'Amount'})

# 4.2 Create Amount-based features
print("\n🔧 Creating additional features:")
df['Amount_Log'] = np.log1p(np.abs(df['Amount']))
print("   ✅ Created 'Amount_Log' (log-transformed amount)")

# 4.3 Feature importance preview using correlation
print("\n📊 Feature Importance (Correlation with Target):")
feature_corr = df.corr()['Class'].drop('Class').abs().sort_values(ascending=False)
print(feature_corr.head(10).to_string())

# Plot feature importance
fig, ax = plt.subplots(figsize=(12, 8))
top_15 = feature_corr.head(15)
bars = ax.barh(range(len(top_15)), top_15.values, color=plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(top_15))))
ax.set_yticks(range(len(top_15)))
ax.set_yticklabels(top_15.index)
ax.set_xlabel('Absolute Correlation with Target')
ax.set_title('Top 15 Features by Correlation with Target', fontweight='bold')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '10_feature_importance.png'), dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: 10_feature_importance.png")

# ----------------------------------------------------------
# Story 5: Handling Categorical Values
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STORY 5: HANDLING CATEGORICAL VALUES")
print("=" * 60)

# 5.1 Check for categorical columns
print("\n🔍 Checking for categorical columns:")
categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

if categorical_cols:
    print(f"   Found categorical columns: {categorical_cols}")
    # Apply Label Encoding or One-Hot Encoding
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    for col in categorical_cols:
        df[col] = le.fit_transform(df[col])
        print(f"   ✅ Encoded '{col}' using LabelEncoder")
else:
    print("   ✅ All features are already numerical (PCA-transformed)")
    print("   No categorical encoding needed")

# 5.2 Handle Class Imbalance using SMOTE
print("\n🔧 Handling Class Imbalance with SMOTE:")

# Separate features and target
X = df.drop(columns=['Class'])
y = df['Class']

print(f"\n   Before SMOTE:")
print(f"   Class 0 (Approved): {(y == 0).sum():,}")
print(f"   Class 1 (Rejected): {(y == 1).sum():,}")
print(f"   Ratio: 1:{(y == 0).sum() // (y == 1).sum()}")

# Apply StandardScaler to all features
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# Save the scaler for later use in the Flask app
joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.pkl'))
print(f"\n   ✅ Scaler saved to: models/scaler.pkl")

# Train-test split BEFORE SMOTE (to avoid data leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n   📊 Train-Test Split (80/20):")
print(f"   Training set: {X_train.shape[0]:,} samples")
print(f"   Test set:     {X_test.shape[0]:,} samples")

# Apply SMOTE only on training data
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print(f"\n   After SMOTE (Training Data Only):")
print(f"   Class 0 (Approved): {(y_train_resampled == 0).sum():,}")
print(f"   Class 1 (Rejected): {(y_train_resampled == 1).sum():,}")
print(f"   Ratio: 1:1 (Balanced ✅)")

# Visualize before and after SMOTE
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Before SMOTE
before_counts = [y_train.value_counts()[0], y_train.value_counts()[1]]
axes[0].bar(['Approved (0)', 'Rejected (1)'], before_counts, color=['#2ecc71', '#e74c3c'], edgecolor='black')
axes[0].set_title('Before SMOTE (Training Data)', fontweight='bold')
axes[0].set_ylabel('Count')
for i, v in enumerate(before_counts):
    axes[0].text(i, v + 500, f'{v:,}', ha='center', fontweight='bold')

# After SMOTE
after_counts = [pd.Series(y_train_resampled).value_counts()[0], pd.Series(y_train_resampled).value_counts()[1]]
axes[1].bar(['Approved (0)', 'Rejected (1)'], after_counts, color=['#2ecc71', '#e74c3c'], edgecolor='black')
axes[1].set_title('After SMOTE (Training Data)', fontweight='bold')
axes[1].set_ylabel('Count')
for i, v in enumerate(after_counts):
    axes[1].text(i, v + 500, f'{v:,}', ha='center', fontweight='bold')

plt.suptitle('Effect of SMOTE on Class Distribution', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '11_smote_effect.png'), dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: 11_smote_effect.png")

# 5.3 Save preprocessed data for Model Building
preprocessed_data = {
    'X_train': X_train_resampled,
    'X_test': X_test,
    'y_train': y_train_resampled,
    'y_test': y_test,
    'feature_names': X.columns.tolist()
}

joblib.dump(preprocessed_data, os.path.join(MODEL_DIR, 'preprocessed_data.pkl'))
print(f"\n✅ Preprocessed data saved to: models/preprocessed_data.pkl")

# ----------------------------------------------------------
# Summary
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("✅ EPIC 3 COMPLETE: DATA PRE-PROCESSING")
print("=" * 60)
print(f"""
SUMMARY OF PREPROCESSING:
1. Duplicates:     {duplicate_count} duplicate rows removed
2. Missing Values: {total_missing} missing values handled
3. Data Cleaning:  Time → Hour feature, Amount outlier analysis
4. Feature Eng:    RobustScaler on Amount, Log transform, Correlation analysis
5. Encoding:       All features numerical, SMOTE applied for class balance
6. Train/Test:     80/20 split with stratification
7. Final Features: {len(X.columns)}
8. Training Samples (after SMOTE): {len(X_train_resampled):,}
9. Test Samples: {len(X_test):,}
""")
