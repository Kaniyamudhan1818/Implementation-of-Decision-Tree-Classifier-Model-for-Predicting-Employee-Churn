# Implementation-of-Decision-Tree-Classifier-Model-for-Predicting-Employee-Churn

## AIM:
To write a program to implement the Decision Tree Classifier Model for Predicting Employee Churn.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. .Load employee data and split it into training and testing sets.

2.Train a Decision Tree classifier using entropy as the split criterion.

3.Evaluate the model using accuracy, confusion matrix, and classification report.

4.Use the trained model to predict whether a new employee will stay or leave.

## Program:

### Program to implement the Decision Tree Classifier Model for Predicting Employee Churn.
### Developed by: KANIYAMUDHAN V
### RegisterNumber:  212224040148
```
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn import metrics
import warnings
warnings.filterwarnings("ignore")

# 1) Load dataset
csv_path = "Employee.csv"
try:
    data = pd.read_csv(csv_path)
    print(f"Loaded dataset from '{csv_path}' successfully!")
except FileNotFoundError:
    print(f"'{csv_path}' not found. Generating a synthetic dataset so you can run the code...")
    # Generate realistic synthetic data for employee churn
    np.random.seed(42)
    n_samples = 1000
    data = pd.DataFrame({
        'satisfaction_level': np.random.uniform(0.1, 1.0, n_samples),
        'last_evaluation': np.random.uniform(0.4, 1.0, n_samples),
        'number_project': np.random.randint(2, 8, n_samples),
        'average_montly_hours': np.random.randint(100, 310, n_samples),
        'time_spend_company': np.random.randint(2, 10, n_samples),
        'Work_accident': np.random.choice([0, 1], n_samples, p=[0.85, 0.15]),
        'promotion_last_5years': np.random.choice([0, 1], n_samples, p=[0.98, 0.02]),
        'salary': np.random.choice(['low', 'medium', 'high'], n_samples, p=[0.5, 0.4, 0.1]),
        'left': np.random.choice([0, 1], n_samples, p=[0.75, 0.25])
    })

# 2) Quick inspection
print("Data shape:", data.shape)
display(data.head())
print("\nInfo:")
display(data.info())
print("\nMissing values per column:\n", data.isnull().sum())
print("\nTarget distribution (left):")
display(data["left"].value_counts())

# 3) Handle missing values
if data.isnull().any().any():
    print("\nDropping rows with missing values...")
    data = data.dropna()
    print("New shape after dropna:", data.shape)

# 4) Encode categorical columns
if 'salary' in data.columns:
    le = LabelEncoder()
    data['salary'] = le.fit_transform(data['salary'].astype(str))
    print("\nSalary classes (label encoding mapping):")
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    print(mapping)

# 5) Define features (X) and target (y)
feature_cols = [
    "satisfaction_level", "last_evaluation", "number_project",
    "average_montly_hours", "time_spend_company",
    "Work_accident", "promotion_last_5years", "salary"
]

missing_feats = [c for c in feature_cols if c not in data.columns]
if missing_feats:
    raise ValueError(f"Missing expected feature columns in dataset: {missing_feats}")

X = data[feature_cols]
y = data["left"]

display(X.head())

# 6) Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=100, stratify=y if len(y.unique())>1 else None
)
print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")

# 7) Initialize and train Decision Tree
dt = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)
dt.fit(X_train, y_train)

# 8) Predict on test data
y_pred = dt.predict(X_test)

# 9) Evaluation
acc = metrics.accuracy_score(y_test, y_pred)
print(f"\nAccuracy on test set: {acc:.4f}")

print("\nConfusion Matrix:")
cm = metrics.confusion_matrix(y_test, y_pred)
print(cm)

print("\nClassification Report:")
print(metrics.classification_report(y_test, y_pred, digits=4))

# 10) Example: predict for a new employee
new_employee = [[0.5, 0.8, 9, 260, 6, 0, 1, 1]]
pred = dt.predict(new_employee)
print(f"\nPrediction for new employee {new_employee[0]}: {pred} ->", "left" if pred[0]==1 else "stayed")

# 11) Visualize the decision tree
plt.figure(figsize=(16,10))
plot_tree(
    dt,
    feature_names=feature_cols,
    class_names=['stayed','left'],
    filled=True,
    rounded=True,
    fontsize=10
)
plt.title("Decision Tree for Employee Churn")
plt.show()

# 12) show feature importances
importances = pd.Series(dt.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\nFeature importances:")
display(importances)
```


## Output:

<img width="1386" height="567" alt="image" src="https://github.com/user-attachments/assets/eb94df1f-fd32-4a61-b92a-19a40a44460a" />
<img width="682" height="365" alt="image" src="https://github.com/user-attachments/assets/fc8ebb88-25fd-45b9-a941-02d92bfa9aad" />
<img width="1182" height="627" alt="image" src="https://github.com/user-attachments/assets/89e3a177-697f-4e6d-ac9e-2223f3b31d1e" />
<img width="806" height="502" alt="image" src="https://github.com/user-attachments/assets/ad57f894-9918-4508-af56-d1c9a088c4c0" />
<img width="677" height="325" alt="image" src="https://github.com/user-attachments/assets/8db0b218-34b6-4cad-8f22-1f020ec7f9e2" />


## Result:
Thus the program to implement the  Decision Tree Classifier Model for Predicting Employee Churn is written and verified using python programming.
