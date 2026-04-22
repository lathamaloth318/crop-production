# -*- coding: utf-8 -*-
"""
Created on Wed Apr 22 17:25:20 2026

@author: keerthi
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import warnings
warnings.filterwarnings('ignore')

print("="*50)
print("INT375 SYLLABUS IMPLEMENTATION & ML PIPELINE")
print("="*50)

# ==========================================
# UNIT II: PANDAS & NUMPY (Data Manipulation)
# ==========================================
print("\n--- [UNIT II] Loading & Cleaning Data ---")

# UPDATED: Using your exact local file path with 'r' to handle Windows backslashes
file_path = r"C:\Users\nandu\Downloads\crop_production_dataset (1).csv"
df = pd.read_csv(file_path)

# Clean text formatting
text_cols = ['Crop_Type', 'State', 'District', 'Season']
for col in text_cols:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip()

# Handling missing data using Pandas and NumPy
num_cols = ['Area_Hectare', 'Rainfall_mm', 'Temperature_C', 'Fertilizer_Used_kg', 'Production_Tons']
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

print(f"Dataset Shape: {df.shape}")

# ==========================================
# UNIT IV: EDA & SUMMARY STATISTICS
# ==========================================
print("\n--- [UNIT IV] Exploratory Data Analysis ---")
print("Summary Statistics:\n", df[num_cols].describe().T[['mean', 'min', 'max', 'std']])

# Calculating Covariance and Correlation
cov_matrix = df[num_cols].cov()
corr_matrix = df[num_cols].corr()

# ==========================================
# UNIT V: BASIC STATISTICS & HYPOTHESIS TESTING
# ==========================================
print("\n--- [UNIT V] Hypothesis Testing ---")
# Hypothesis: Does 'Kharif' season have different average production than 'Rabi' season?
# Null Hypothesis (H0): Means are equal.
kharif_prod = df[df['Season'] == 'Kharif']['Production_Tons'].dropna()
rabi_prod = df[df['Season'] == 'Rabi']['Production_Tons'].dropna()

if len(kharif_prod) > 0 and len(rabi_prod) > 0:
    t_stat, p_val = stats.ttest_ind(kharif_prod, rabi_prod, equal_var=False)
    print(f"T-Test Results -> T-Statistic: {t_stat:.4f}, P-Value: {p_val:.4f}")
    if p_val < 0.05:
        print("Conclusion: Reject H0 -> Significant difference in production between Kharif and Rabi.")
    else:
        print("Conclusion: Accept H0 -> No significant difference.")

# ==========================================
# PRE-PROCESSING FOR ML
# ==========================================
le = LabelEncoder()
for col in text_cols:
    if col in df.columns:
        df[col + "_Enc"] = le.fit_transform(df[col])

features = [col + "_Enc" for col in text_cols] + ['Area_Hectare', 'Rainfall_mm', 'Temperature_C', 'Fertilizer_Used_kg']
X = df[features]
y = df['Production_Tons']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# UNIT VI: MACHINE LEARNING (Linear Regression)
# ==========================================
print("\n--- [UNIT VI] Machine Learning: Linear Regression ---")
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("MODEL PERFORMANCE:")
print("MAE  :", mean_absolute_error(y_test, y_pred))
print("RMSE :", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2   :", r2_score(y_test, y_pred))

# ==========================================
# UNIT III: DATA VISUALIZATION (10 GRAPHS)
# ==========================================
print("\n--- [UNIT III] Generating 10 Visualizations ---")
sns.set_theme(style="whitegrid")

# 1. Histogram (Probability Distribution - Unit 5)
plt.figure(figsize=(8, 5))
sns.histplot(df['Production_Tons'], kde=True, color='skyblue', bins=30)
plt.title("1. Production Probability Distribution")
plt.xlabel("Production (Tons)")
plt.tight_layout()
plt.show()

# 2. Correlation Heatmap (Unit 4)
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("2. Correlation Heatmap (Covariance & Correlation)")
plt.tight_layout()
plt.show()

# 3. Outlier Detection Boxplot (Unit 4)
plt.figure(figsize=(10, 5))
sns.boxplot(x=df['Season'], y=df['Production_Tons'], palette="Set2")
plt.title("3. Outlier Detection by Season")
plt.tight_layout()
plt.show()

# 4. Actual vs Predicted (Linear Regression - Unit 6)
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, alpha=0.6, color='purple')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.title("4. ML Model: Actual vs Predicted Production")
plt.xlabel("Actual Production")
plt.ylabel("Predicted Production")
plt.tight_layout()
plt.show()

# 5. Rainfall vs Production Scatter (EDA)
plt.figure(figsize=(8, 5))
sns.scatterplot(x=df['Rainfall_mm'], y=df['Production_Tons'], hue=df['Season'], alpha=0.7)
plt.title("5. Rainfall vs Production by Season")
plt.tight_layout()
plt.show()

# 6. Temperature vs Production
plt.figure(figsize=(8, 5))
sns.regplot(x=df['Temperature_C'], y=df['Production_Tons'], scatter_kws={'alpha':0.5, 'color':'red'}, line_kws={'color':'black'})
plt.title("6. Temperature vs Production (with Trend Line)")
plt.tight_layout()
plt.show()

# 7. Average Production by Crop Type (Bar Chart)
plt.figure(figsize=(10, 5))
avg_prod = df.groupby('Crop_Type')['Production_Tons'].mean().sort_values(ascending=False)
sns.barplot(x=avg_prod.index, y=avg_prod.values, palette="viridis")
plt.xticks(rotation=45)
plt.title("7. Average Production by Crop Type")
plt.ylabel("Avg Production (Tons)")
plt.tight_layout()
plt.show()

# 8. Pie Chart: Distribution of Seasons
plt.figure(figsize=(7, 7))
season_counts = df['Season'].value_counts()
plt.pie(season_counts, labels=season_counts.index, autopct='%1.1f%%', startangle=140, colors=sns.color_palette("pastel"))
plt.title("8. Crop Count Distribution Across Seasons")
plt.show()

# 9. Area vs Fertilizer Usage
plt.figure(figsize=(8, 5))
sns.scatterplot(x=df['Area_Hectare'], y=df['Fertilizer_Used_kg'], color='green', alpha=0.6)
plt.title("9. Area Hectare vs Fertilizer Usage")
plt.tight_layout()
plt.show()

# 10. Pairplot of Summary Statistics Data
features_pair = ['Production_Tons', 'Rainfall_mm', 'Temperature_C']
sns.pairplot(df[features_pair], diag_kind='kde', corner=True, plot_kws={'alpha': 0.5})
plt.suptitle("10. Pairplot of Core Numerical Variables", y=1.02)
plt.show()