import pandas as pd
from sklearn.linear_model import LogisticRegression
import pickle
import numpy as np

# 1. Weather Prediction Model (Dummy Data for Logistic Regression)
# Features: Temp, Humidity, WindSpeed, Pressure -> Prediction: Rain (1) or No Rain (0)
X_weather = np.array([[30, 80, 15, 1010], [20, 40, 5, 1015], [35, 90, 20, 1005], [15, 30, 10, 1020]])
y_weather = np.array([1, 0, 1, 0]) 
weather_model = LogisticRegression()
weather_model.fit(X_weather, y_weather)
pickle.dump(weather_model, open('weather_model.pkl', 'wb'))

# 2. Diabetes Prediction Model (Dummy Data)
# Features: Glucose, BMI, Age, Insulin -> Prediction: Diabetic (1) or Not (0)
X_diabetes = np.array([[150, 30, 45, 100], [85, 22, 25, 50], [180, 35, 50, 200], [90, 20, 21, 40]])
y_diabetes = np.array([1, 0, 1, 0])
diabetes_model = LogisticRegression()
diabetes_model.fit(X_diabetes, y_diabetes)
pickle.dump(diabetes_model, open('diabetes_model.pkl', 'wb'))

print("Models saved successfully!")