# ============================================================
# EPIC 1: DATA COLLECTION
# Story 1: Download the dataset and prepare it for analysis
# ============================================================

import os
import pandas as pd
import numpy as np

# ----------------------------------------------------------
# 1.1 Download / Load the Dataset
# ----------------------------------------------------------
# Dataset: Credit Card Fraud Detection (Kaggle - MLG-ULB)
# URL: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# ----------------------------------------------------------

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
DATA_FILE = os.path.join(DATA_DIR, "creditcard.csv")

# Ensure the data directory exists
os.makedirs(DATA_DIR, exist_ok=True)

if not os.path.exists(DATA_FILE):
    print("=" * 60)
    print("Dataset not found locally. Attempting to download...")
    print("=" * 60)
    try:
        import opendatasets as od
        # This will prompt for Kaggle username and API key
        # Get your API key from: https://www.kaggle.com/settings → API → Create New Token
        od.download(
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
            data_dir=DATA_DIR
        )
        # opendatasets creates a subfolder — move the file up
        subfolder = os.path.join(DATA_DIR, "creditcardfraud")
        if os.path.exists(os.path.join(subfolder, "creditcard.csv")):
            import shutil
            shutil.move(os.path.join(subfolder, "creditcard.csv"), DATA_FILE)
            shutil.rmtree(subfolder)
            print("✅ Dataset downloaded and saved to:", DATA_FILE)
    except Exception as e:
        print(f"❌ Auto-download failed: {e}")
        print("\n📥 MANUAL DOWNLOAD INSTRUCTIONS:")
        print("1. Go to: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
        print("2. Click 'Download' button")
        print("3. Extract 'creditcard.csv' from the ZIP file")
        print(f"4. Place it in: {DATA_DIR}")
        print("5. Re-run this script")
        exit(1)
else:
    print(f"✅ Dataset found at: {DATA_FILE}")

# ----------------------------------------------------------
# 1.2 Load the Dataset into a Pandas DataFrame
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("LOADING DATASET")
print("=" * 60)

df = pd.read_csv(DATA_FILE)

# ----------------------------------------------------------
# 1.3 Basic Dataset Overview
# ----------------------------------------------------------
print("\n📊 DATASET SHAPE:")
print(f"   Rows: {df.shape[0]:,}")
print(f"   Columns: {df.shape[1]}")

print("\n📋 COLUMN NAMES:")
for i, col in enumerate(df.columns, 1):
    print(f"   {i:2d}. {col}")

print("\n🔍 DATA TYPES:")
print(df.dtypes.to_string())

print("\n📈 FIRST 5 ROWS:")
print(df.head().to_string())

print("\n📉 LAST 5 ROWS:")
print(df.tail().to_string())

# ----------------------------------------------------------
# 1.4 Dataset Information
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("DATASET INFO")
print("=" * 60)
df.info()

# ----------------------------------------------------------
# 1.5 Target Variable Distribution
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("TARGET VARIABLE DISTRIBUTION (Class)")
print("=" * 60)

class_counts = df['Class'].value_counts()
class_pct = df['Class'].value_counts(normalize=True) * 100

print(f"\n   Class 0 (Approved/Genuine):  {class_counts[0]:,} ({class_pct[0]:.3f}%)")
print(f"   Class 1 (Rejected/Fraud):    {class_counts[1]:,} ({class_pct[1]:.3f}%)")
print(f"\n   Imbalance Ratio: 1:{class_counts[0] // class_counts[1]}")

# ----------------------------------------------------------
# 1.6 Summary Report
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("✅ DATA COLLECTION COMPLETE")
print("=" * 60)
print(f"""
SUMMARY:
- Dataset: Credit Card Fraud Detection (Kaggle)
- Total Transactions: {df.shape[0]:,}
- Total Features: {df.shape[1] - 1} (V1-V28 + Time + Amount)
- Target Variable: Class (0 = Approved, 1 = Rejected)
- Genuine Transactions: {class_counts[0]:,}
- Fraudulent Transactions: {class_counts[1]:,}
- Dataset is HIGHLY IMBALANCED ({class_pct[1]:.3f}% fraud)
- No missing values: {df.isnull().sum().sum() == 0}
""")
