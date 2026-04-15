# from flask import Flask, render_template, request
# import pickle
# import numpy as np

# app = Flask(__name__)

# # Models load karein
# weather_model = pickle.load(open('weather_model.pkl', 'rb'))
# diabetes_model = pickle.load(open('diabetes_model.pkl', 'rb'))

# @app.route('/')
# def home():
#     return render_template('index.html')

# @app.route('/predict_weather', methods=['POST'])
# def predict_weather():
#     input_features = [float(x) for x in request.form.values()]
#     features = [np.array(input_features)]
#     prediction = weather_model.predict(features)
    
#     result = "Rain Expected 🌧️" if prediction[0] == 1 else "Clear Skies ☀️"
#     return render_template('index.html', weather_text=f'Result: {result}')

# @app.route('/predict_diabetes', methods=['POST'])
# def predict_diabetes():
#     input_features = [float(x) for x in request.form.values()]
#     features = [np.array(input_features)]
#     prediction = diabetes_model.predict(features)
    
#     result = "High Risk (Diabetic) ⚠️" if prediction[0] == 1 else "Normal (Healthy) ✅"
#     return render_template('index.html', diabetes_text=f'Result: {result}')

# if __name__ == "__main__":
#     app.run(debug=True)

from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Models load karein
weather_model = pickle.load(open('weather_model.pkl', 'rb'))
diabetes_model = pickle.load(open('diabetes_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

# --- Weather Prediction (Manual Input) ---
@app.route('/predict_weather', methods=['POST'])
def predict_weather():
    features = [float(x) for x in request.form.values()]
    prediction = weather_model.predict([np.array(features)])
    result = "Rain Expected 🌧️" if prediction[0] == 1 else "Clear Skies ☀️"
    return render_template('index.html', weather_text=result)

# --- Sugar Detection (Dataset Upload) ---
@app.route('/predict_diabetes', methods=['POST'])
def predict_diabetes():
    if 'file' not in request.files:
        return render_template('index.html', diabetes_text="No file uploaded")
    
    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', diabetes_text="No file selected")

    if file:
        # CSV file read karein
        df = pd.read_csv(file)
        
        # Maan lijiye CSV mein columns hain: Glucose, BMI, Age, Insulin
        # Hum sirf pehli row ka result dikhayenge ya puri list
        test_data = df[['Glucose', 'BMI', 'Age', 'Insulin']].values
        
        predictions = diabetes_model.predict(test_data)
        
        # Result taiyar karein
        count_diabetic = sum(predictions)
        total = len(predictions)
        
        res_text = f"Analyzed {total} records. Found {count_diabetic} potential cases."
        if predictions[0] == 1:
            final_status = "Status: Diabetic Risk detected in top record! ⚠️"
        else:
            final_status = "Status: Healthy / No risk in top record. ✅"
            
        return render_template('index.html', diabetes_text=f"{res_text} | {final_status}")

if __name__ == "__main__":
    app.run(debug=True)
