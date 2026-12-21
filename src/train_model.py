import joblib
import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score


# 1. LOAD DATASET

df = pd.read_csv("data/student_career_success_dataset.csv")

# Remove Not Placed records
df = df[df["Career_Field"] != "Not Placed"].copy()

# Remove unnecessary columns
df = df.drop(columns=[
    "Student_ID",
    "Interview_Score",
    "Employability_Score"
])


# 2. DATA PREPROCESSING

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

df = pd.get_dummies(
    df,
    columns=["University_Year", "Major"],
    dtype=int
)

# Separate features and target
X = df.drop(columns=["Career_Field"])
y = df["Career_Field"]

print("Dataset shape:", df.shape)
print("Number of input features:", X.shape[1])
print("Number of career categories:", y.nunique())


# 3. SPLIT DATASET

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# 4. BASELINE MODEL

baseline = DummyClassifier(
    strategy="most_frequent"
)

baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_test)

baseline_accuracy = accuracy_score(
    y_test,
    baseline_pred
)

print("\n===== BASELINE MODEL =====")
print("Baseline Accuracy:", round(baseline_accuracy * 100, 2), "%")


# 5. RANDOM FOREST MODEL

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)

print("\n===== RANDOM FOREST EVALUATION =====")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Macro F1-Score:", round(macro_f1, 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# 6. EXTRA TREES MODEL

extra_model = ExtraTreesClassifier(
    n_estimators=80,
    max_depth=15,
    min_samples_leaf=10,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

extra_model.fit(X_train, y_train)

extra_pred = extra_model.predict(X_test)

extra_accuracy = accuracy_score(
    y_test,
    extra_pred
)

extra_macro_f1 = f1_score(
    y_test,
    extra_pred,
    average="macro"
)

print("\n===== EXTRA TREES EVALUATION =====")
print("Accuracy:", round(extra_accuracy * 100, 2), "%")
print("Macro F1-Score:", round(extra_macro_f1, 4))

print("\nClassification Report:")
print(classification_report(y_test, extra_pred))


# 7. TOP 3 CAREER RECOMMENDATIONS

probabilities = extra_model.predict_proba(X_test)

print("\n===== TOP 3 CAREER RECOMMENDATIONS =====")

student_index = 0

student_probabilities = probabilities[student_index]

top_3_indices = student_probabilities.argsort()[-3:][::-1]

for rank, index in enumerate(top_3_indices, start=1):

    career = extra_model.classes_[index]

    probability = student_probabilities[index]

    print(
        f"{rank}. {career}: {probability * 100:.2f}%"
    )

# 8. FEATURE IMPORTANCE

importance_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": extra_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== TOP 10 IMPORTANT FEATURES =====")

print(
    importance_df.head(10).to_string(index=False)
)


# 9. SAVE TRAINED MODEL

os.makedirs("models", exist_ok=True)

joblib.dump(
    extra_model,
    "models/career_model.pkl"
)

joblib.dump(
    X_train.columns.tolist(),
    "models/feature_names.pkl"
)

print("\nModel saved successfully!")
print("Location: models/career_model.pkl")
print("Feature names saved successfully!")