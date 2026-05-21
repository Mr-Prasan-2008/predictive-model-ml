# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

# Step 2: Load Dataset
df = sns.load_dataset('titanic')

# Basic info
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nColumn Names:", df.columns.tolist())
print("\nData Types:")
print(df.dtypes)
# Step 3: Statistical Summary
print("Statistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# Step 4: Data Cleaning
# Fill missing age with median
df['age'].fillna(df['age'].median(), inplace=True)

# Fill missing embarked with mode
df['embarked'].fillna(df['embarked'].mode()[0], inplace=True)

# Drop deck column (too many nulls)
df.drop(columns=['deck'], inplace=True)

# Encode categorical columns
le = LabelEncoder()
df['sex_encoded'] = le.fit_transform(df['sex'])
df['embarked_encoded'] = le.fit_transform(df['embarked'])

# New feature: family size
df['family_size'] = df['sibsp'] + df['parch'] + 1

print("\nAfter Cleaning - Null Values:")
print(df.isnull().sum())
print("\nSurvival Rate:", df['survived'].mean().round(3))
print("\nSurvival by Gender:")
print(df.groupby('sex')['survived'].mean())
print("\nSurvival by Class:")
print(df.groupby('pclass')['survived'].mean())
# Step 5: Visualizations
sns.set_style("whitegrid")
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Titanic EDA - Visual Analysis', fontsize=16, fontweight='bold')

# Plot 1: Survival Count
sns.countplot(x='survived', data=df,
             palette=['#e74c3c', '#2ecc71'], ax=axes[0,0])
axes[0,0].set_title('Survival Count')
axes[0,0].set_xticklabels(['Not Survived', 'Survived'])

# Plot 2: Survival by Gender
survival_sex = df.groupby('sex')['survived'].mean().reset_index()
sns.barplot(x='sex', y='survived', data=survival_sex,
           palette=['#3498db', '#e91e8c'], ax=axes[0,1])
axes[0,1].set_title('Survival Rate by Gender')
axes[0,1].set_ylim(0, 1)

# Plot 3: Survival by Class
survival_cls = df.groupby('pclass')['survived'].mean().reset_index()
sns.barplot(x='pclass', y='survived', data=survival_cls,
           palette='Blues_r', ax=axes[0,2])
axes[0,2].set_title('Survival Rate by Class')

# Plot 4: Age Distribution
df['age'].plot(kind='hist', bins=30, ax=axes[1,0],
              color='#9b59b6', edgecolor='white', alpha=0.8)
axes[1,0].set_title('Age Distribution')
axes[1,0].axvline(df['age'].mean(), color='red',
                   linestyle='--', label=f'Mean: {df["age"].mean():.1f}')
axes[1,0].legend()

# Plot 5: Fare by Class (Boxplot)
df.boxplot(column='fare', by='pclass', ax=axes[1,1])
axes[1,1].set_title('Fare Distribution by Class')
axes[1,1].set_xlabel('Passenger Class')

# Plot 6: Correlation Heatmap
numeric_df = df[['survived', 'pclass', 'age',
                 'sibsp', 'parch', 'fare']]
corr = numeric_df.corr()
sns.heatmap(corr, annot=True, fmt='.2f',
           cmap='coolwarm', ax=axes[1,2], center=0)
axes[1,2].set_title('Correlation Heatmap')

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plots saved!")
# Step 6: Print Key Insights
print("="*50)
print("KEY INSIGHTS FROM TITANIC EDA")
print("="*50)

total = len(df)
survived = df['survived'].sum()
print(f"\n1. Total Passengers : {total}")
print(f"   Survived         : {survived} ({survived/total*100:.1f}%)")
print(f"   Not Survived     : {total-survived} ({(total-survived)/total*100:.1f}%)")

print("\n2. Survival by Gender:")
for sex, rate in df.groupby('sex')['survived'].mean().items():
    print(f"   {sex.capitalize():8s}: {rate*100:.1f}%")

print("\n3. Survival by Class:")
for cls, rate in df.groupby('pclass')['survived'].mean().items():
    print(f"   Class {cls}: {rate*100:.1f}%")

print("\n4. Age Statistics:")
print(f"   Mean Age  : {df['age'].mean():.1f}")
print(f"   Median Age: {df['age'].median():.1f}")
print(f"   Min Age   : {df['age'].min():.2f}")
print(f"   Max Age   : {df['age'].max():.0f}")

print("\n5. Correlation with Survival:")
numeric_df = df[['survived', 'pclass', 'age',
                 'sex_encoded', 'fare', 'family_size']]
corr = numeric_df.corr()['survived'].drop('survived')
for col, val in corr.sort_values(key=abs, ascending=False).items():
    print(f"   {col:15s}: {val:+.3f}")

print("\n✓ EDA Complete!")