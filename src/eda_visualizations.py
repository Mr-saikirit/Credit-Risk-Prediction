# ============================================
# Exploratory Data Analysis & Visualizations
# Credit Risk Prediction Project
# ============================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --------------------------------------------
# Basic setup
# --------------------------------------------
sns.set_style("whitegrid")

# Create visualizations folder if not exists
os.makedirs("visualizations", exist_ok=True)

# --------------------------------------------
# Load dataset
# --------------------------------------------
df = pd.read_csv("data/credit_risk_custom_dataset.csv")

# --------------------------------------------
# 1. Class Distribution
# --------------------------------------------
plt.figure(figsize=(6, 4))
sns.countplot(x="Credit_Risk", data=df)
plt.title("Credit Risk Class Distribution")
plt.xlabel("Credit Risk (0 = Low Risk, 1 = High Risk)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("visualizations/class_distribution.png")
plt.close()

# --------------------------------------------
# 2. Credit Score vs Credit Risk
# --------------------------------------------
plt.figure(figsize=(6, 4))
sns.boxplot(x="Credit_Risk", y="Credit_Score", data=df)
plt.title("Credit Score vs Credit Risk")
plt.tight_layout()
plt.savefig("visualizations/credit_score_vs_risk.png")
plt.close()

# --------------------------------------------
# 3. Income vs Credit Risk
# --------------------------------------------
plt.figure(figsize=(6, 4))
sns.boxplot(x="Credit_Risk", y="Income", data=df)
plt.title("Income vs Credit Risk")
plt.tight_layout()
plt.savefig("visualizations/income_vs_risk.png")
plt.close()

# --------------------------------------------
# 4. Loan Amount vs Credit Risk
# --------------------------------------------
plt.figure(figsize=(6, 4))
sns.boxplot(x="Credit_Risk", y="Loan_Amount", data=df)
plt.title("Loan Amount vs Credit Risk")
plt.tight_layout()
plt.savefig("visualizations/loan_amount_vs_risk.png")
plt.close()

# --------------------------------------------
# 5. Correlation Heatmap
# --------------------------------------------
encoded_df = pd.get_dummies(df, drop_first=True)

plt.figure(figsize=(12, 8))
sns.heatmap(
    encoded_df.corr(),
    cmap="coolwarm",
    linewidths=0.3
)
plt.title("Correlation Heatmap of Credit Risk Features")
plt.tight_layout()
plt.savefig("visualizations/correlation_heatmap.png")
plt.close()

# --------------------------------------------
# Done
# --------------------------------------------
print("✅ All visualizations created successfully!")
print("📁 Saved inside the 'visualizations/' folder")
