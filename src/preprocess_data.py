
import pandas as pd

# Load dataset
df = pd.read_csv("data/student_career_success_dataset.csv")

# Remove students without a placement career category
df = df[df["Career_Field"] != "Not Placed"].copy()

# Remove ID and outcome-related columns
df = df.drop(columns=[
    "Student_ID",
    "Interview_Score",
    "Employability_Score"
])

# Ordinal encoding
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

df["Academic_Performance"] = df[
    "Academic_Performance"
].map(academic_mapping)

df["English_Proficiency"] = df[
    "English_Proficiency"
].map(english_mapping)

df["Leadership_Experience"] = df[
    "Leadership_Experience"
].map(leadership_mapping)

# One-hot encoding
df = pd.get_dummies(
    df,
    columns=["University_Year", "Major"],
    dtype=int
)

# Separate features and target
X = df.drop(columns=["Career_Field"])
y = df["Career_Field"]

print("===== ENCODING RESULTS =====")

print("\nEncoded dataset shape:", df.shape)
print("Input feature count:", X.shape[1])

print("\nEncoded columns:")
print(X.columns.tolist())

print("\nMissing values after encoding:")
print(df.isnull().sum().sum())

print("Duplicate records:", df.duplicated().sum())

print("\n===== CAREER FIELD DISTRIBUTION =====")
print(df["Career_Field"].value_counts())

print("\nEncoding completed successfully!")



