# In Colab, run this in a separate cell first:
# !pip install gradio

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import gradio as gr

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# ================================
# LOAD DATA
# ================================
df = pd.read_csv("/content/heart_disease_risk_dataset_earlymed.csv")

print("Columns:", list(df.columns))
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# ================================
# PREPROCESSING
# ================================

# 1. Remove duplicates
df = df.drop_duplicates()

# 2. Fill missing values
# numeric columns -> mean
for col in df.select_dtypes(include=np.number).columns:
    df[col] = df[col].fillna(df[col].mean())

# text columns -> most common value
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# 3. Convert text columns to numbers
encoders = {}
for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# ================================
# FEATURES AND TARGET
# ================================
feats = df.columns[:-1]     # all columns except the last
target = df.columns[-1]     # last column is the answer

X = df[feats]
y = df[target]

print("\nTarget column:", target)
print("Class counts:")
print(y.value_counts())

# ================================
# TRAIN TEST SPLIT (split first)
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================================
# SCALING (learn only from train data)
# ================================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ================================
# MODELS
# ================================
lr = LogisticRegression(max_iter=1000)
dt = DecisionTreeClassifier(random_state=42)
rf = RandomForestClassifier(n_estimators=150, random_state=42)

lr.fit(X_train, y_train)
dt.fit(X_train, y_train)
rf.fit(X_train, y_train)

# ================================
# PREDICTIONS
# ================================
lr_pred = lr.predict(X_test)
dt_pred = dt.predict(X_test)
rf_pred = rf.predict(X_test)

# ================================
# EVALUATION
# ================================
def show(name, pred):
    print("\n=====", name, "=====")
    print("Accuracy :", accuracy_score(y_test, pred) * 100)
    print("Precision:", precision_score(y_test, pred, average='weighted') * 100)
    print("Recall   :", recall_score(y_test, pred, average='weighted') * 100)
    print("Confusion matrix:")
    print(confusion_matrix(y_test, pred))

show("RANDOM FOREST", rf_pred)
show("DECISION TREE", dt_pred)
show("LOGISTIC REGRESSION", lr_pred)

# ================================
# FEATURE IMPORTANCE
# ================================
imp = rf.feature_importances_

plt.figure(figsize=(8, 8))
plt.barh(feats, imp)
plt.title("Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.show()

# ================================
# MODEL COMPARISON
# ================================
names = ["Logistic Regression", "Decision Tree", "Random Forest"]
accs = [
    accuracy_score(y_test, lr_pred),
    accuracy_score(y_test, dt_pred),
    accuracy_score(y_test, rf_pred)
]

plt.figure()
plt.bar(names, accs)
plt.title("Model Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy")
plt.show()

# ================================
# SAVE MODEL
# ================================
with open("heart_model.pkl", "wb") as f:
    pickle.dump(rf, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# ================================
# PREDICTION FUNCTION
# ================================
def predict_fn(*vals):
    row = pd.DataFrame([vals], columns=feats)
    row_scaled = scaler.transform(row)
    result = rf.predict(row_scaled)[0]

    if result == 1:
        return "High Risk of Heart Disease"
    else:
        return "Low Risk of Heart Disease"

# ================================
# GRADIO APP
# ================================
boxes = []
for col in feats:
    boxes.append(gr.Number(label=col))

app = gr.Interface(
    fn=predict_fn,
    inputs=boxes,
    outputs="text",
    title="Heart Disease Risk Detection",
    description="Enter patient details to check heart disease risk. For learning purposes only, not medical advice."
)

app.launch()
