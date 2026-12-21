
import pandas as pd

# Load Kaggle dataset
df = pd.read_csv("data/student_career_success_dataset.csv")


print("\n===== CAREER FIELD ANALYSIS =====")

print("\nAvailable Career Fields:")
print(df["Career_Field"].value_counts())

print("\nUnique Career Fields:")
print(df["Career_Field"].nunique())

print("\nStudent Academic Majors:")
print(df["Major"].value_counts())

print("\nProgramming Skill Distribution:")
print(df["Programming_Skill"].value_counts())