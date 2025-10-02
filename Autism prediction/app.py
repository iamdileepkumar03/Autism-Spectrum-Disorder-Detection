from flask import Flask, request, render_template, jsonify
import pickle
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Load the model and encoders
model_path = os.path.join(os.path.dirname(__file__), 'Autism Prediction', 'best_model.pkl')
encoders_path = os.path.join(os.path.dirname(__file__), 'Autism Prediction', 'encoders.pkl')

with open(model_path, 'rb') as f:
    model = pickle.load(f)

with open(encoders_path, 'rb') as f:
    encoders = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        data = request.form.to_dict()
        
        # Ensure all required features are present
        required_features = ['A1_Score', 'A2_Score', 'A3_Score', 'A4_Score', 'A5_Score', 
                            'A6_Score', 'A7_Score', 'A8_Score', 'A9_Score', 'A10_Score', 
                            'age', 'gender', 'ethnicity', 'jaundice', 'austim', 
                            'contry_of_res', 'used_app_before', 'result', 'relation']
        
        # Create DataFrame from input data
        input_df = pd.DataFrame([data])
        
        # Convert numeric features to appropriate types
        numeric_features = ['A1_Score', 'A2_Score', 'A3_Score', 'A4_Score', 'A5_Score', 
                           'A6_Score', 'A7_Score', 'A8_Score', 'A9_Score', 'A10_Score', 
                           'age', 'result']
        
        for feature in numeric_features:
            if feature in input_df.columns:
                input_df[feature] = pd.to_numeric(input_df[feature])
        
        # Preprocess the input data using the encoders
        for column in input_df.columns:
            if column in encoders:
                input_df[column] = encoders[column].transform(input_df[column].values.reshape(-1, 1))
        
        # Make prediction
        prediction = model.predict(input_df)
        probability = model.predict_proba(input_df)
        
        result = {
            'prediction': int(prediction[0]),
            'probability': float(probability[0][1]),
            'message': 'Autism Spectrum Disorder detected' if prediction[0] == 1 else 'No Autism Spectrum Disorder detected'
        }
        
        return render_template('result.html', result=result)
    
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)