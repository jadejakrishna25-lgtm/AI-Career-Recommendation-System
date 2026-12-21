
import pandas as pd
from sklearn.model_selection import train_test_split

# Load the original dataset
df = pd.read_csv("data/student_career_success_dataset.csv")

# Remove Not Placed records
df = df[df["Career_Field"] != "Not Placed"].copy()

# Remove unnecessary and outcome-related columns
df = df.drop(columns=[
    "Student_ID",
    "Interview_Score",
    "Employability_Score"
])

# Encode categorical columns
academic_mapping = {
    "Poor": 0, "Average": 1, "Good": 2, "Excellent": 3
}
english_mapping = {
    "Basic": 0, "Intermediate": 1, "Advanced": 2
}
leadership_mapping = {"No": 0, "Yes": 1}

df["Academic_Performance"] = df["Academic_Performance"].map(academic_mapping)
df["English_Proficiency"] = df["English_Proficiency"].map(english_mapping)
df["Leadership_Experience"] = df["Leadership_Experience"].map(leadership_mapping)

df = pd.get_dummies(
    df,
    columns=["University_Year", "Major"],
    dtype=int
)

# Separate input features and target
X = df.drop(columns=["Career_Field"])
y = df["Career_Field"]

# Split into training and testing datasets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("===== TRAIN-TEST SPLIT RESULTS =====")
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))
