
import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load trained model and feature names
model = joblib.load("models/career_model.pkl")
feature_names = joblib.load("models/feature_names.pkl")

st.set_page_config(
    page_title="AI Career Recommendation",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 AI Career Recommendation System")
st.write(
    "Discover career options based on your academic performance, "
    "skills and experience."
)

st.info("Enter your details below to receive your top 3 career recommendations.")

# Student input form
with st.form("career_form"):

    st.subheader("Academic Information")

    age = st.number_input("Age", min_value=16, max_value=60, value=21)
    attendance = st.slider("Attendance Percentage", 0, 100, 80)
    study_hours = st.slider("Study Hours Per Week", 0, 80, 20)
    cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=7.5, step=0.1)

    university_year = st.selectbox(
        "University Year",
        ["Freshman", "Sophomore", "Junior", "Senior"]
    )

    major = st.selectbox(
        "Major",
        [
            "Computer Science",
            "Software Engineering",
            "Artificial Intelligence",
            "Data Science",
            "Cybersecurity",
            "Information Technology",
            "Business Analytics",
            "Electrical Engineering"
        ]
    )

    academic_performance = st.selectbox(
        "Academic Performance",
        ["Poor", "Average", "Good", "Excellent"]
    )

    st.subheader("Skills and Experience")

    programming_skill = st.slider("Programming Skill", 0, 100, 60)
    projects = st.number_input("Projects Completed", 0, 50, 2)
    certifications = st.number_input("Certifications", 0, 30, 1)
    hackathons = st.number_input("Hackathons", 0, 30, 0)
    internships = st.number_input("Internships", 0, 20, 0)

    leadership = st.selectbox(
        "Leadership Experience",
        ["No", "Yes"]
    )

    english = st.selectbox(
        "English Proficiency",
        ["Basic", "Intermediate", "Advanced"]
    )

    communication = st.slider("Communication Skills", 0, 100, 70)
    teamwork = st.slider("Teamwork", 0, 100, 70)
    problem_solving = st.slider("Problem Solving", 0, 100, 70)

    submitted = st.form_submit_button("Predict My Career")

if submitted:

    # Create input dataframe
    input_data = pd.DataFrame([{
        "Age": age,
        "Attendance_Percentage": attendance,
        "Study_Hours_Per_Week": study_hours,
        "CGPA": cgpa,
        "Programming_Skill": programming_skill,
        "Projects_Completed": projects,
        "Certifications": certifications,
        "Hackathons": hackathons,
        "Internships": internships,
        "Leadership_Experience": 1 if leadership == "Yes" else 0,
        "Communication_Skills": communication,
        "Teamwork": teamwork,
        "Problem_Solving": problem_solving,
        "University_Year": university_year,
        "Major": major,
        "Academic_Performance": {
            "Poor": 0,
            "Average": 1,
            "Good": 2,
            "Excellent": 3
        }[academic_performance],
        "English_Proficiency": {
            "Basic": 0,
            "Intermediate": 1,
            "Advanced": 2
        }[english]
    }])

    # One-hot encode categorical columns
    input_data = pd.get_dummies(
        input_data,
        columns=["University_Year", "Major"]
    )

    # Match training feature columns
    input_data = input_data.reindex(
        columns=feature_names,
        fill_value=0
    )

    # Predict career recommendations
    probabilities = model.predict_proba(input_data)[0]

    top_3_indices = np.argsort(probabilities)[-3:][::-1]

    st.success("Career recommendations generated successfully!")

    st.subheader("Your Top 3 Career Recommendations")

    for rank, index in enumerate(top_3_indices, start=1):
        career = model.classes_[index]
        score = probabilities[index] * 100

        st.markdown(f"### {rank}. {career}")
        st.progress(float(probabilities[index]))
        st.write(f"Model score: {score:.2f}%")

    st.caption(
        "Note: These are model prediction scores based on a synthetic "
        "dataset. They are not guaranteed measures of career suitability "
        "or future success."
    )
