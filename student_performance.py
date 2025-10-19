# ---------------------------------------------
# Case Study: Student Performance Analysis
# Dataset: student-mat.csv (UCI)
# ---------------------------------------------

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ---------------------------------------------
# Step 2: Load Dataset
# ---------------------------------------------
data = pd.read_csv("student-mat.csv", sep=';')
print("✅ Dataset Loaded Successfully")
print("Shape:", data.shape)
print(data.head())

# ---------------------------------------------
# Step 3: Preprocessing
# ---------------------------------------------
# Encode categorical columns
le = LabelEncoder()
for col in data.columns:
    if data[col].dtype == 'object':
        data[col] = le.fit_transform(data[col])

# Split features and target
X = data.drop('G3', axis=1)
y = data['G3']

# Normalize data
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("✅ Data Preprocessing Completed")

# ---------------------------------------------
# Step 4: EDA and Visualization
# ---------------------------------------------

# 1. Final grade distribution
plt.hist(y, bins=10, color='skyblue', edgecolor='black')
plt.title("Distribution of Final Grades (G3)")
plt.xlabel("Final Grade")
plt.ylabel("Count")
plt.show()

# 2. Correlation Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(pd.DataFrame(data).corr(), cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# 3. Study Time vs Final Grade
sns.boxplot(x=data['studytime'], y=data['G3'])
plt.title("Study Time vs Final Grade")
plt.xlabel("Study Time (1=Low, 4=High)")
plt.ylabel("Final Grade")
plt.show()

# 4. Absences vs Final Grade
plt.scatter(data['absences'], data['G3'], color='orange')
plt.title("Absences vs Final Grade")
plt.xlabel("Absences")
plt.ylabel("Final Grade")
plt.show()

# 5. Mother's Education vs Final Grade
sns.barplot(x=data['Medu'], y=data['G3'])
plt.title("Mother's Education vs Final Grade")
plt.xlabel("Mother Education Level")
plt.ylabel("Average Final Grade")
plt.show()

print("✅ Data Visualization Completed")

# ---------------------------------------------
# Step 5: Model Building (MLP)
# ---------------------------------------------
model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
model.fit(X_train, y_train)
print("✅ Model Training Completed")

# ---------------------------------------------
# Step 6: Model Evaluation
# ---------------------------------------------
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("\n📊 Model Evaluation Metrics:")
print(f"Mean Squared Error: {mse:.3f}")
print(f"R² Score: {r2:.3f}")

# Error distribution
errors = y_test - y_pred
plt.hist(errors, bins=20, color='lightgreen', edgecolor='black')
plt.title("Error Distribution")
plt.xlabel("Prediction Error")
plt.ylabel("Count")
plt.show()

print("\n✅ Project Completed Successfully")

# ---------------------------------------------
# Step 7: Insights and Conclusion
# ---------------------------------------------
print("""
📘 Conclusion:
The model predicts students' final exam grades (G3) based on various academic and social factors.

Insights:
- Higher study time → higher final grades.
- More absences → lower grades.
- Mother's education level correlates positively with performance.
- Moderate correlation between G2 (2nd term grade) and G3 (final grade).

R² score of {:.2f} shows the model predicts reasonably well.
Future improvements can include adding more student attributes, tuning model layers, or merging datasets.
""".format(r2))
