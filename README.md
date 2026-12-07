# Heart Disease Risk Prediction

A machine learning project that predicts whether a person is at high or low risk of heart disease from health details. It compares three models and includes a simple web app built with Gradio.

## Models Used
- Logistic Regression
- Decision Tree
- Random Forest (final model)

## Dataset
Heart disease risk dataset (`heart_disease_risk_dataset_earlymed.csv`), downloaded from Kaggle.
Source: ADD LINK HERE

## Steps
1. Removed duplicate rows
2. Filled missing values (mean for numbers, most common value for text)
3. Converted text columns to numbers
4. Split data into 80% training and 20% testing
5. Scaled the features with StandardScaler
6. Trained and compared the three models
7. Saved the Random Forest model with pickle

## Results

| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| Logistic Regression | XX% | XX% | XX% |
| Decision Tree | XX% | XX% | XX% |
| Random Forest | XX% | XX% | XX% |

Recall is important here because missing a sick patient is worse than a false alarm.

## Web App
The Gradio app lets you enter patient details and shows High Risk or Low Risk.

![App screenshot](screenshot.png)

## How to Run
1. Open `heart_disease_risk_prediction.ipynb` in Google Colab
2. Upload the dataset CSV
3. Run all cells

Or run locally:

```
pip install -r requirements.txt
python heart_disease_model.py
```

## Technologies
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Gradio

## Disclaimer
This project is for learning purposes only and is not medical advice.
