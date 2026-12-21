
# AI Career Recommendation System

## Project Overview
The AI Career Recommendation System is a machine learning application that recommends suitable career options based on a student's academic performance, technical skills, and experience.

The system uses an Extra Trees Classifier to generate the top three career recommendations.

## Objectives
- Analyze student academic and skill information.
- Predict potential career fields using machine learning.
- Generate the top three career recommendations.
- Provide an easy-to-use web interface.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Joblib

## Dataset
Student Career Success Prediction Dataset from Kaggle.

Dataset URL:
https://www.kaggle.com/datasets/mobeenfatimah/student-career-success-prediction-dataset

Note: The dataset is synthetic and does not represent verified real-world student outcomes.

## Machine Learning Model
Extra Trees Classifier

- Training and testing split: 80:20
- Random state: 42
- Input features: 27
- Career categories: 16

## Model Evaluation

The final ExtraTrees model was evaluated using 7,808 test records.

- Top-1 Accuracy: 39.49%
- Top-3 Accuracy: 100.00%
- Number of Career Categories: 16
- Input Features: 27

The model was trained using a synthetic dataset. These results reflect performance on the held-out portion of that dataset and do not guarantee real-world career suitability or success.


## Application Features
- Student information input form
- Academic and skill assessment
- Top three career recommendations
- Model prediction scores
- Interactive Streamlit interface

## How to Run

1. Install Python 3.12.
2. Open the project folder in the terminal.
3. Create a virtual environment.
4. Install dependencies:

   pip install -r requirements.txt

5. Run the application:

   streamlit run app.py

## Project Structure

AI_Career_Recommendation/
- app.py
- requirements.txt
- README.md
- data/
- models/
- src/

## Future Enhancements
- Use real-world student data.
- Improve model accuracy and generalization.
- Add career descriptions and skill development suggestions.
- Improve prediction confidence calibration.
