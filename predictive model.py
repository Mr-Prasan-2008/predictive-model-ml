import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. Load Data ──────────────────────────────────────────
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)
print("Dataset loaded! Shape:", df.shape)

# ── 2. Drop unwanted columns ──────────────────────────────
df.drop(['Name', 'Ticket', 'Cabin', 'PassengerId'], axis=1, inplace=True)

# ── 3. Fix NaN - PROPERLY ────────────────────────────────
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Fare'].fillna(df['Fare'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# ── 4. Encode categorical columns ────────────────────────
df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)

# ── 5. Final NaN check ───────────────────────────────────
print("\nNaN check after cleaning:")
print(df.isnull().sum())  # Ellam 0 irukanum!

# ── 6. Split Data ─────────────────────────────────────────
X = df.drop('Survived', axis=1)
y = df['Survived']

# Extra safety - drop any remaining NaN rows
X = X.dropna()
y = y[X.index]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTrain size:", X_train.shape)
print("Test size:", X_test.shape)

# ── 7. Train Models ───────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc  = accuracy_score(y_test, pred)
    results[name] = acc
    print(f"{name}: {acc*100:.2f}%")

# ── 8. Confusion Matrix ───────────────────────────────────
plt.figure(figsize=(6,4))
cm = confusion_matrix(y_test, models["Random Forest"].predict(X_test))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Survived','Survived'],
            yticklabels=['Not Survived','Survived'])
plt.title("Confusion Matrix - Random Forest")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# ── 9. ROC Curve ──────────────────────────────────────────
plt.figure(figsize=(6,4))
for name, model in models.items():
    prob = model.predict_proba(X_test)[:,1]
    fpr, tpr, _ = roc_curve(y_test, prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr,tpr):.2f})")

plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - All Models")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curve.png")
plt.show()

# ── 10. Model Comparison Chart ────────────────────────────
plt.figure(figsize=(6,4))
plt.bar(results.keys(), [v*100 for v in results.values()],
        color=['#4C72B0','#55A868','#C44E52'])
plt.ylabel("Accuracy (%)")
plt.title("Model Comparison")
plt.ylim(60, 100)
plt.tight_layout()
plt.savefig("model_comparison.png")
plt.show()

print("\nDone! All charts saved.")