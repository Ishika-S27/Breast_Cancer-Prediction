# -----------------------------
# 🎯 Breast Cancer Prediction using Machine Learning
# Developed by: Ishika Sakhare
# -----------------------------

# Importing required libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 1: Load Dataset
dataset = load_breast_cancer()
df = pd.DataFrame(dataset.data, columns=dataset.feature_names)
df['label'] = dataset.target

print("📊 Data Dimensions:", df.shape)
print("\n🎯 Output Classes:", list(dataset.target_names))

# Step 2: Separate features and target variable
X = df.drop('label', axis=1)
y = df['label']

# Step 3: Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Step 4: Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 5: Build and Train the Model
rf_model = RandomForestClassifier(n_estimators=120, random_state=10)
rf_model.fit(X_train, y_train)

# Step 6: Model Prediction
y_pred = rf_model.predict(X_test)

# Step 7: Evaluate Performance
accuracy = accuracy_score(y_test, y_pred)
print("\n✅ Model Accuracy: {:.2f}%".format(accuracy * 100))
print("\n📋 Classification Report:\n", classification_report(y_test, y_pred))

# Step 8: Visualize Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, cmap="Purples", fmt='d')
plt.title("Confusion Matrix of Breast Cancer Model")
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.savefig('confusion_matrix.png')
plt.close()

# Step 9: Feature Importance Visualization
importance = pd.Series(rf_model.feature_importances_, index=dataset.feature_names)
importance.nlargest(10).plot(kind='barh', color='salmon')
plt.title("Top 10 Most Influential Features")
plt.xlabel("Importance Level")
plt.savefig('feature_importance.png')
plt.close()

# Step 10: Demo Prediction for a Random Patient
print("\n🧪 Testing on a Random Sample")
test_sample = X_test[0].reshape(1, -1)
prediction = rf_model.predict(test_sample)
confidence = rf_model.predict_proba(test_sample)[0][1] * 100

if prediction[0] == 0:
    print("🔴 Prediction: Malignant (Cancer Detected)")
    print(f"➡️ The person is likely to have cancer with a confidence of {100 - confidence:.2f}%")
else:
    print("🟢 Prediction: Benign (No Cancer Detected)")
    print(f"➡️ The person is unlikely to have cancer with a confidence of {confidence:.2f}%")
