import os
import pickle
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from preprocessing import preprocess_text
from train import train_model

app = Flask(__name__, static_folder='../frontend')
CORS(app)

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'backend', 'model.pkl')
VECTORIZER_PATH = os.path.join(BASE_DIR, 'backend', 'vectorizer.pkl')
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')

# Load model and vectorizer safely
def load_models():
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        with open(VECTORIZER_PATH, 'rb') as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    except FileNotFoundError:
        print("Model files not found. They will be loaded after training.")
        return None, None

model, vectorizer = load_models()

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/<path:path>')
def static_files(path):
    return send_from_directory(app.static_folder, path)

@app.route('/predict', methods=['POST'])
def predict():
    global model, vectorizer
    if not model or not vectorizer:
        model, vectorizer = load_models()
        if not model or not vectorizer:
            return jsonify({"error": "Model not loaded. Please contact the administrator to train the model."}), 500

    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({"error": "No text provided"}), 400
        
    text = data['text'].strip()
    if not text:
        return jsonify({"error": "Input text is empty"}), 400

    # Preprocess
    clean_text = preprocess_text(text)
    if not clean_text:
         return jsonify({"error": "Text is too short or lacks meaningful content."}), 400

    # Vectorize
    vector = vectorizer.transform([clean_text])
    
    # Predict
    prediction = model.predict(vector)[0] # 0 = Real, 1 = Fake
    
    # Get probabilities
    probabilities = model.predict_proba(vector)[0]
    confidence = float(max(probabilities)) * 100
    
    result = "FAKE" if prediction == 1 else "REAL"
    
    return jsonify({
        "result": result,
        "confidence": round(confidence, 2)
    })

@app.route('/admin/retrain', methods=['POST'])
def retrain():
    global model, vectorizer
    
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
        
    if not file.filename.endswith('.csv'):
        return jsonify({"error": "Must be a CSV file"}), 400
        
    # Save the uploaded dataset
    save_path = os.path.join(DATASET_DIR, 'sample_data.csv')
    file.save(save_path)
    
    # Retrain
    try:
        accuracy = train_model(save_path)
        # Reload models
        model, vectorizer = load_models()
        return jsonify({
            "message": "Model retrained successfully!",
            "accuracy": round(accuracy * 100, 2)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
