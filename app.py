from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Load model
try:
    model_data = joblib.load('talent_prediction_model.pkl')
    model = model_data['model']
    feature_names = model_data['feature_names']
    print("✅ Model loaded successfully!")
    print(f"📊 Feature names: {feature_names}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None
    feature_names = []

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500
    
    try:
        # Get data from request
        data = request.get_json()
        print("📥 Received data:", data)
        
        # Create DataFrame with correct feature order
        input_data = pd.DataFrame([[
            int(data['age']),
            int(data['education']), 
            int(data['experience']),
            int(data['skills_score']),
            int(data['interview_score']),
            int(data['previous_projects']),
            int(data['communication_skills'])
        ]], columns=feature_names)
        
        print("📊 Input data for prediction:")
        print(input_data)
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)
        
        print(f"🎯 Raw prediction: {prediction}")
        print(f"📈 Probabilities: {probabilities}")
        
        # Handle probability calculation
        if probabilities.shape[1] == 1:
            probability = float(probabilities[0][0])
            print("ℹ️ Only one class detected")
        else:
            probability = float(probabilities[0][1]) if prediction == 1 else float(probabilities[0][0])
            print(f"✅ Multiple classes - Using probability: {probability}")
        
        result = {
            'prediction': int(prediction),
            'probability': probability,
            'status': 'success'
        }
        
        print(f"🎉 Final result: {result}")
        return jsonify(result)
        
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/test')
def test():
    return jsonify({'message': 'Flask server is working!'})

if __name__ == '__main__':
    print("🚀 Starting Talent Prediction Server...")
    print("📁 Current directory:", os.getcwd())
    print("📊 Files in directory:", os.listdir('.'))
    app.run(debug=True, port=5000, host='0.0.0.0')