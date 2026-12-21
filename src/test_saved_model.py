
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split

# 1. Load saved model and feature names
model = joblib.load("models/career_model.pkl")
feature_names = joblib.load("models/feature_names.pkl")

# 2. Load original dataset
df = pd.read_csv("data/student_career_success_dataset.csv")

# 3. Remove Not Placed records
df = df[df["Career_Field"] != "Not Placed"].copy()

# 4. Remove unnecessary and outcome-related columns
df = df.drop(columns=[
    "Student_ID",
    "Interview_Score",
    "Employability_Score"
])

# 5. Encode categorical values
academic_mapping = {
    "Poor": 0,
    "Average": 1,
    "Good": 2,
    "Excellent": 3
}

english_mapping = {
    "Basic": 0,
    "Intermediate": 1,
    "Advanced": 2
}

leadership_mapping = {
    "No": 0,
    "Yes": 1
}

df["Academic_Performance"] = df["Academic_Performance"].map(
    academic_mapping
)

df["English_Proficiency"] = df["English_Proficiency"].map(
    english_mapping
)

df["Leadership_Experience"] = df["Leadership_Experience"].map(
    leadership_mapping
)

# 6. Convert categorical columns into numerical columns
df = pd.get_dummies(
    df,
    columns=["University_Year", "Major"],
    dtype=int
)

# 7. Separate input features and actual career labels
X = df.drop(columns=["Career_Field"])
y = df["Career_Field"]

# 8. Arrange features in the original training order
X = X.reindex(columns=feature_names, fill_value=0)

# 9. Recreate the same train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 10. Select one unseen student
student = X_test.iloc[[0]]

actual_career = y_test.iloc[0]

# 11. Predict career
prediction = model.predict(student)

# 12. Get top 3 recommendations
probabilities = model.predict_proba(student)[0]

top_3 = probabilities.argsort()[-3:][::-1]

# 13. Display results
print("===== SAVED MODEL TEST =====")

print("Actual Career:", actual_career)
print("Predicted Career:", prediction[0])

print("\nTop 3 Career Recommendations:")

for rank, index in enumerate(top_3, start=1):
    career = model.classes_[index]
    probability = probabilities[index]

    print(f"{rank}. {career}: {probability * 100:.2f}%")


# ===== TOP-3 ACCURACY =====


from sklearn.metrics import top_k_accuracy_score

print("\n===== TOP-3 ACCURACY VERIFICATION =====")

# Get prediction scores for ALL test students
all_probabilities = model.predict_proba(X_test)

print("Prediction matrix shape:", all_probabilities.shape)

verified_accuracy = top_k_accuracy_score(
    y_test,
    all_probabilities,
    k=3,
    labels=model.classes_
)

print(f"Verified Top-3 Accuracy: {verified_accuracy * 100:.2f}%")



import numpy as np
from sklearn.metrics import accuracy_score

# Top-1 predictions for all test students
top_1_predictions = model.classes_[np.argmax(all_probabilities, axis=1)]

# Top-3 predictions for all test students
top_3_indices = np.argsort(all_probabilities, axis=1)[:, -3:]

top_3_correct = sum(
    y_test.iloc[i] in model.classes_[top_3_indices[i]]
    for i in range(len(y_test))
)

print("\n===== FINAL MODEL EVALUATION =====")
print(f"Top-1 Accuracy: {accuracy_score(y_test, top_1_predictions) * 100:.2f}%")
print(f"Top-3 Accuracy: {top_3_correct / len(y_test) * 100:.2f}%")
print(f"Test Students: {len(y_test)}")
