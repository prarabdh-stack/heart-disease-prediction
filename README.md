# Heart Disease Prediction using Machine Learning

This project predicts the presence of heart disease using machine learning on the Cleveland Heart Disease dataset.

It uses a **Random Forest Classifier** and follows a complete machine learning workflow including:

- Data loading
- Data preprocessing
- Exploratory Data Analysis
- Feature scaling
- Train-test split
- Model training
- Model evaluation
- Feature importance analysis
- Sample patient prediction

## Project Overview

Heart disease prediction is a binary classification problem where the model predicts whether a patient has heart disease or not based on clinical parameters.

The dataset contains 13 medical input features and one target variable.

## Features Used

- Age
- Sex
- Chest pain type
- Resting blood pressure
- Serum cholesterol
- Fasting blood sugar
- Resting ECG result
- Maximum heart rate achieved
- Exercise-induced angina
- ST depression
- Slope of ST segment
- Number of major vessels
- Thalassemia type

## Tech Stack

- Python
- NumPy
- pandas
- scikit-learn
- Matplotlib
- Seaborn

## Algorithm Used

### Random Forest Classifier

Random Forest is an ensemble learning algorithm that builds multiple decision trees and combines their outputs for better classification performance.

Key parameters used:

- `n_estimators = 100`
- `max_depth = 6`
- `class_weight = "balanced"`
- `random_state = 42`

## Model Evaluation

The model is evaluated using:

- Accuracy
- Confusion Matrix
- Classification Report
- Sensitivity / Recall
- Specificity
- ROC Curve
- AUC Score
- Feature Importance

## Results

- Accuracy: **75.41%**
- Sensitivity / Recall: **97.87%**
- Dataset size: **303 patient records**
- Train-Test Split: **80:20**

In a healthcare prediction context, recall is important because missing a positive disease case can be more risky than producing a false alarm.

## How to Run

Clone the repository:

```bash
git clone https://github.com/prarabdh-stack/heart-disease-prediction.git
cd heart-disease-prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python heart_disease_prediction.py
```

## Output

The script generates:

- EDA plots
- Confusion matrix
- Feature importance chart
- ROC curve
- Model metrics

## Future Improvements

- Try Logistic Regression, SVM, XGBoost, and Neural Networks
- Perform hyperparameter tuning
- Improve dataset size and data quality
- Deploy the model using Flask or Streamlit
- Add a simple web interface for patient input

## Author

Prarabdh Shukla
