# ============================================================
# EPIC 5: APPLICATION BUILDING
# Story 2: Build the Python Script (Flask Application)
# ============================================================

import os
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify

# ----------------------------------------------------------
# Initialize Flask App
# ----------------------------------------------------------
app = Flask(__name__)

# ----------------------------------------------------------
# Load Model and Scaler
# ----------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

try:
    best_model = joblib.load(os.path.join(MODEL_DIR, 'best_model.pkl'))
    scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
    metadata = joblib.load(os.path.join(MODEL_DIR, 'model_metadata.pkl'))
    feature_names = metadata['feature_names']
    model_name = metadata['best_model_name']
    print(f"✅ Model loaded: {model_name}")
    print(f"✅ Features: {len(feature_names)}")
except FileNotFoundError as e:
    print(f"❌ Error loading model: {e}")
    print("   Please run notebooks/03_data_preprocessing.py and 04_model_building.py first!")
    best_model = None
    scaler = None
    feature_names = []
    model_name = "Not loaded"


# ----------------------------------------------------------
# Routes
# ----------------------------------------------------------
@app.route('/')
def home():
    """Render the home page with the prediction form"""
    return render_template('index.html', model_name=model_name)


@app.route('/predict', methods=['POST'])
def predict():
    """Process the form input and return prediction"""
    try:
        # Get form data
        input_data = {}
        
        # Get all V1-V28 features
        for i in range(1, 29):
            feature = f'V{i}'
            value = request.form.get(feature, 0)
            input_data[feature] = float(value) if value else 0.0
        
        # Get Amount and Hour
        amount = float(request.form.get('Amount', 0))
        input_data['Amount'] = amount
        
        # Add engineered features (must match preprocessing)
        input_data['Hour'] = int(request.form.get('Hour', 12))
        input_data['Amount_Log'] = np.log1p(np.abs(amount))
        
        # Create DataFrame with correct feature order
        input_df = pd.DataFrame([input_data])
        
        # Ensure column order matches training data
        input_df = input_df.reindex(columns=feature_names, fill_value=0)
        
        # Scale the input
        input_scaled = scaler.transform(input_df)
        
        # Make prediction
        prediction = best_model.predict(input_scaled)[0]
        probability = best_model.predict_proba(input_scaled)[0]
        
        # Determine result
        if prediction == 0:
            result = "APPROVED"
            confidence = probability[0] * 100
            status = "success"
        else:
            result = "REJECTED"
            confidence = probability[1] * 100
            status = "danger"
        
        return render_template('result.html',
                               result=result,
                               confidence=f"{confidence:.2f}",
                               status=status,
                               model_name=model_name,
                               amount=amount)
    
    except Exception as e:
        return render_template('result.html',
                               result="ERROR",
                               confidence="0",
                               status="error",
                               model_name=model_name,
                               amount=0,
                               error=str(e))


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions (JSON)"""
    try:
        data = request.get_json()
        
        input_df = pd.DataFrame([data])
        input_df = input_df.reindex(columns=feature_names, fill_value=0)
        input_scaled = scaler.transform(input_df)
        
        prediction = best_model.predict(input_scaled)[0]
        probability = best_model.predict_proba(input_scaled)[0]
        
        return jsonify({
            'prediction': 'APPROVED' if prediction == 0 else 'REJECTED',
            'class': int(prediction),
            'confidence': float(max(probability) * 100),
            'probability_approved': float(probability[0]),
            'probability_rejected': float(probability[1]),
            'model': model_name
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400


# ----------------------------------------------------------
# Run the Application
# ----------------------------------------------------------
if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🚀 CREDIT CARD APPROVAL PREDICTION APP")
    print("=" * 60)
    print(f"   Model: {model_name}")
    print(f"   Features: {len(feature_names)}")
    print(f"   URL: http://127.0.0.1:5000")
    print("=" * 60)
    
    app.run(debug=True, host='127.0.0.1', port=5000)
