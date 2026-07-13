# ============================================================
# EPIC 2: VISUALIZING AND ANALYSING THE DATA
# ============================================================

# ----------------------------------------------------------
# Story 1: Import the required Python libraries
# ----------------------------------------------------------
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

# Set visualization style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# Create output directory for plots
PLOT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

print("✅ All libraries imported successfully!")
print(f"   - pandas version: {pd.__version__}")
print(f"   - numpy version: {np.__version__}")
print(f"   - seaborn version: {sns.__version__}")

# ----------------------------------------------------------
# Story 2: Read and Explore the Dataset
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STORY 2: READ AND EXPLORE THE DATASET")
print("=" * 60)

DATA_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "creditcard.csv")
df = pd.read_csv(DATA_FILE)

# Basic exploration
print(f"\n📊 Dataset Shape: {df.shape}")
print(f"\n🔍 First 5 Rows:")
print(df.head())

print(f"\n📋 Dataset Info:")
df.info()

print(f"\n📈 Statistical Summary:")
print(df.describe())

# Target variable analysis
print(f"\n🎯 Target Variable (Class) Distribution:")
print(df['Class'].value_counts())
print(f"\nPercentage:")
print(df['Class'].value_counts(normalize=True) * 100)

# Identify features and target
features = df.columns[:-1].tolist()  # All columns except 'Class'
target = 'Class'
print(f"\n📌 Features ({len(features)}): {features[:5]}... + {len(features)-5} more")
print(f"📌 Target: {target}")

# ----------------------------------------------------------
# Story 3: Univariate Analysis
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STORY 3: UNIVARIATE ANALYSIS")
print("=" * 60)

# 3.1 Target Class Distribution - Bar Chart
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Bar chart
class_counts = df['Class'].value_counts()
colors = ['#2ecc71', '#e74c3c']
labels = ['Approved (0)', 'Rejected (1)']
axes[0].bar(labels, class_counts.values, color=colors, edgecolor='black', linewidth=0.5)
axes[0].set_title('Transaction Class Distribution', fontweight='bold')
axes[0].set_ylabel('Count')
for i, v in enumerate(class_counts.values):
    axes[0].text(i, v + 2000, f'{v:,}', ha='center', fontweight='bold')

# Pie chart
axes[1].pie(class_counts.values, labels=labels, colors=colors,
            autopct='%1.3f%%', startangle=90, explode=(0, 0.1),
            shadow=True, textprops={'fontsize': 11})
axes[1].set_title('Transaction Class Percentage', fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '01_class_distribution.png'), dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: 01_class_distribution.png")

# 3.2 Distribution of 'Amount' feature
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(df['Amount'], bins=50, color='#3498db', edgecolor='black', alpha=0.7)
axes[0].set_title('Distribution of Transaction Amount', fontweight='bold')
axes[0].set_xlabel('Amount')
axes[0].set_ylabel('Frequency')

axes[1].hist(df[df['Amount'] < 500]['Amount'], bins=50, color='#9b59b6', edgecolor='black', alpha=0.7)
axes[1].set_title('Distribution of Amount (< $500)', fontweight='bold')
axes[1].set_xlabel('Amount')
axes[1].set_ylabel('Frequency')

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '02_amount_distribution.png'), dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: 02_amount_distribution.png")

# 3.3 Distribution of 'Time' feature
fig, ax = plt.subplots(figsize=(12, 5))
ax.hist(df['Time'], bins=50, color='#e67e22', edgecolor='black', alpha=0.7)
ax.set_title('Distribution of Transaction Time', fontweight='bold')
ax.set_xlabel('Time (seconds from first transaction)')
ax.set_ylabel('Frequency')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '03_time_distribution.png'), dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: 03_time_distribution.png")

# 3.4 Box plots for Amount
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].boxplot(df['Amount'], vert=True)
axes[0].set_title('Box Plot - Transaction Amount (All)', fontweight='bold')
axes[0].set_ylabel('Amount')

# Amount by class
bp = axes[1].boxplot([df[df['Class'] == 0]['Amount'], df[df['Class'] == 1]['Amount']],
                      labels=['Approved (0)', 'Rejected (1)'], patch_artist=True)
bp['boxes'][0].set_facecolor('#2ecc71')
bp['boxes'][1].set_facecolor('#e74c3c')
axes[1].set_title('Box Plot - Amount by Class', fontweight='bold')
axes[1].set_ylabel('Amount')

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '04_amount_boxplots.png'), dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: 04_amount_boxplots.png")

# 3.5 Distribution of PCA Features (V1-V28)
fig, axes = plt.subplots(4, 7, figsize=(24, 14))
axes = axes.flatten()

for i, col in enumerate([f'V{j}' for j in range(1, 29)]):
    axes[i].hist(df[col], bins=50, color='#3498db', alpha=0.7, edgecolor='none')
    axes[i].set_title(col, fontweight='bold', fontsize=10)
    axes[i].tick_params(labelsize=7)

plt.suptitle('Distribution of PCA Features (V1 - V28)', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '05_pca_features_distribution.png'), dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: 05_pca_features_distribution.png")

# ----------------------------------------------------------
# Story 4: Multivariate Analysis
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STORY 4: MULTIVARIATE ANALYSIS")
print("=" * 60)

# 4.1 Correlation Heatmap
fig, ax = plt.subplots(figsize=(20, 16))
correlation_matrix = df.corr()
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
sns.heatmap(correlation_matrix, mask=mask, annot=False, cmap='RdBu_r',
            center=0, linewidths=0.5, ax=ax, vmin=-1, vmax=1)
ax.set_title('Correlation Heatmap of All Features', fontweight='bold', fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '06_correlation_heatmap.png'), dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: 06_correlation_heatmap.png")

# 4.2 Top correlated features with target
print("\n📊 Top Features Correlated with Target (Class):")
target_corr = correlation_matrix['Class'].drop('Class').abs().sort_values(ascending=False)
print(target_corr.head(10).to_string())

# 4.3 Feature distributions by Class (Top 6 correlated)
top_features = target_corr.head(6).index.tolist()
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i, feature in enumerate(top_features):
    axes[i].hist(df[df['Class'] == 0][feature], bins=50, alpha=0.6,
                 color='#2ecc71', label='Approved', density=True)
    axes[i].hist(df[df['Class'] == 1][feature], bins=50, alpha=0.6,
                 color='#e74c3c', label='Rejected', density=True)
    axes[i].set_title(f'{feature} Distribution by Class', fontweight='bold')
    axes[i].legend()

plt.suptitle('Top Correlated Features: Distribution by Class', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '07_top_features_by_class.png'), dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: 07_top_features_by_class.png")

# 4.4 Box plots of top features by Class
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i, feature in enumerate(top_features):
    data_to_plot = [df[df['Class'] == 0][feature], df[df['Class'] == 1][feature]]
    bp = axes[i].boxplot(data_to_plot, labels=['Approved', 'Rejected'], patch_artist=True)
    bp['boxes'][0].set_facecolor('#2ecc71')
    bp['boxes'][1].set_facecolor('#e74c3c')
    axes[i].set_title(f'{feature} by Class', fontweight='bold')

plt.suptitle('Top Correlated Features: Box Plots by Class', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '08_top_features_boxplots.png'), dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: 08_top_features_boxplots.png")

# 4.5 Pairwise scatter plot of top features
top_4 = target_corr.head(4).index.tolist()
scatter_df = df[top_4 + ['Class']].sample(n=5000, random_state=42)

g = sns.pairplot(scatter_df, hue='Class', palette={0: '#2ecc71', 1: '#e74c3c'},
                 diag_kind='kde', plot_kws={'alpha': 0.5, 's': 15})
g.fig.suptitle('Pairwise Scatter Plot of Top Correlated Features', y=1.02,
               fontsize=16, fontweight='bold')
plt.savefig(os.path.join(PLOT_DIR, '09_pairplot_top_features.png'), dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: 09_pairplot_top_features.png")

# ----------------------------------------------------------
# Story 5: Descriptive Statistical Analysis
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STORY 5: DESCRIPTIVE STATISTICAL ANALYSIS")
print("=" * 60)

# 5.1 Complete Descriptive Statistics
print("\n📊 COMPLETE DESCRIPTIVE STATISTICS:")
desc_stats = df.describe().T
desc_stats['median'] = df.median()
desc_stats['skewness'] = df.skew()
desc_stats['kurtosis'] = df.kurtosis()
print(desc_stats[['count', 'mean', 'std', 'min', '25%', 'median', '75%', 'max', 'skewness', 'kurtosis']])

# 5.2 Statistics by Class
print("\n📊 STATISTICS FOR APPROVED TRANSACTIONS (Class = 0):")
print(df[df['Class'] == 0].describe().T[['mean', 'std', 'min', 'max']])

print("\n📊 STATISTICS FOR REJECTED TRANSACTIONS (Class = 1):")
print(df[df['Class'] == 1].describe().T[['mean', 'std', 'min', 'max']])

# 5.3 Skewness Analysis
print("\n📊 SKEWNESS ANALYSIS:")
skewness = df.skew().sort_values(ascending=False)
print("Highly Positively Skewed (>1):")
print(skewness[skewness > 1].to_string())
print("\nHighly Negatively Skewed (<-1):")
print(skewness[skewness < -1].to_string())

# 5.4 Key Insights Summary
print("\n" + "=" * 60)
print("📝 KEY INSIGHTS FROM EDA")
print("=" * 60)
print(f"""
1. DATASET OVERVIEW:
   - Total transactions: {len(df):,}
   - Fraudulent (Rejected): {len(df[df['Class']==1]):,} ({len(df[df['Class']==1])/len(df)*100:.3f}%)
   - Genuine (Approved): {len(df[df['Class']==0]):,} ({len(df[df['Class']==0])/len(df)*100:.3f}%)

2. CLASS IMBALANCE:
   - Extremely imbalanced dataset (99.83% vs 0.17%)
   - Will need resampling techniques (SMOTE) for model training

3. AMOUNT FEATURE:
   - Fraudulent transactions tend to have lower amounts
   - Mean fraud amount: ${df[df['Class']==1]['Amount'].mean():.2f}
   - Mean genuine amount: ${df[df['Class']==0]['Amount'].mean():.2f}

4. PCA FEATURES:
   - V1-V28 are PCA-transformed (standardized)
   - Some features show clear separation between classes
   - Top discriminating features identified via correlation analysis

5. NO MISSING VALUES:
   - Dataset is complete with no null values

6. OUTLIERS:
   - Significant outliers present in Amount and several V-features
   - Will need handling during preprocessing
""")

print("✅ EPIC 2 COMPLETE: All visualizations saved to 'plots/' directory")
