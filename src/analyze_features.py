
import pandas as pd

df = pd.read_csv("data/student_career_success_dataset.csv")

print("===== COLUMN DATA TYPES =====")
print(df.dtypes)

print("\n===== NUMERICAL COLUMNS =====")
print(df.select_dtypes(include="number").columns.tolist())

print("\n===== CATEGORICAL COLUMNS =====")
print(df.select_dtypes(include="object").columns.tolist())

print("\n===== UNIQUE VALUES IN CATEGORICAL COLUMNS =====")

for col in df.select_dtypes(include="object").columns:
    print(f"\n{col}:")
    print(df[col].nunique())
    print(df[col].unique()[:10])
