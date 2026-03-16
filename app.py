"""
AquaGuard Water Potability - Flask Web Application
A web interface for analyzing water potability using ML.
"""

import os
import json
import numpy as np
from flask import Flask, render_template_string, request, jsonify
import joblib

app = Flask(__name__)

# Constants
MODEL_DIR = 'model_artifacts'
MODEL_FILE = os.path.join(MODEL_DIR, 'water_model.pkl')
META_FILE = os.path.join(MODEL_DIR, 'model_meta.json')

# Global variables
model = None
model_meta = None

# Feature order (must match training)
FEATURES = ['ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate', 
            'Conductivity', 'Organic_carbon', 'Trihalomethanes', 'Turbidity']

# Preset values
PRESETS = {
    'clean': {
        'ph': 7.2,
        'Hardness': 120,
        'Solids': 12000,
        'Chloramines': 4.0,
        'Sulfate': 250,
        'Conductivity': 350,
        'Organic_carbon': 8,
        'Trihalomethanes': 40,
        'Turbidity': 2.0
    },
    'average': {
        'ph': 6.5,
        'Hardness': 180,
        'Solids': 18000,
        'Chloramines': 6.5,
        'Sulfate': 320,
        'Conductivity': 450,
        'Organic_carbon': 15,
        'Trihalomethanes': 60,
        'Turbidity': 4.0
    },
    'polluted': {
        'ph': 4.5,
        'Hardness': 300,
        'Solids': 30000,
        'Chloramines': 10.0,
        'Sulfate': 420,
        'Conductivity': 700,
        'Organic_carbon': 25,
        'Trihalomethanes': 100,
        'Turbidity': 8.0
    }
}


def load_model():
    """Load the trained model and metadata."""
    global model, model_meta
    
    if not os.path.exists(MODEL_FILE):
        return False
    
    model = joblib.load(MODEL_FILE)
    
    with open(META_FILE, 'r') as f:
        model_meta = json.load(f)
    
    return True


def predict_potability(features):
    """Predict water potability."""
    if model is None:
        return None, None
    
    features_array = np.array(features).reshape(1, -1)
    prediction = model.predict(features_array)[0]
    probability = model.predict_proba(features_array)[0]
    
    # Return prediction and confidence
    if prediction == 1:
        return "POTABLE", probability[1] * 100
    else:
        return "NOT POTABLE", probability[0] * 100


# HTML Template
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🌊 AquaGuard - Water Potability Analysis</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        
        body {
            min-height: 100vh;
            background: linear-gradient(135deg, #0a1628 0%, #1a3a5c 50%, #0d2137 100%);
            padding: 20px;
        }
        
        .container {
            max-width: 900px;
            margin: 0 auto;
        }
        
        .header {
            text-align: center;
            color: #fff;
            margin-bottom: 30px;
        }
        
        .header h1 {
            font-size: 2.5rem;
            margin-bottom: 10px;
            background: linear-gradient(90deg, #00d4ff, #00ff88);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }
        
        .header p {
            color: #7eb8da;
            font-size: 1.1rem;
        }
        
        .main-card {
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(10px);
            border-radius: 20px;
            padding: 30px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
        }
        
        .presets {
            display: flex;
            gap: 15px;
            margin-bottom: 30px;
            flex-wrap: wrap;
        }
        
        .preset-btn {
            flex: 1;
            min-width: 120px;
            padding: 12px 20px;
            border: none;
            border-radius: 10px;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
        }
        
        .preset-clean {
            background: linear-gradient(135deg, #00c853, #00e676);
            color: #fff;
        }
        
        .preset-average {
            background: linear-gradient(135deg, #ff9800, #ffc107);
            color: #333;
        }
        
        .preset-polluted {
            background: linear-gradient(135deg, #f44336, #ff5722);
            color: #fff;
        }
        
        .preset-btn:hover {
            transform: translateY(-3px);
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
        }
        
        .form-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }
        
        .form-group {
            display: flex;
            flex-direction: column;
        }
        
        .form-group label {
            color: #7eb8da;
            font-size: 0.9rem;
            margin-bottom: 8px;
            font-weight: 500;
        }
        
        .form-group input {
            padding: 14px 16px;
            border: 2px solid rgba(255, 255, 255, 0.1);
            border-radius: 10px;
            background: rgba(255, 255, 255, 0.05);
            color: #fff;
            font-size: 1rem;
            transition: all 0.3s ease;
        }
        
        .form-group input:focus {
            outline: none;
            border-color: #00d4ff;
            background: rgba(255, 255, 255, 0.1);
        }
        
        .form-group input::placeholder {
            color: rgba(255, 255, 255, 0.3);
        }
        
        .analyze-btn {
            width: 100%;
            padding: 18px;
            background: linear-gradient(135deg, #00d4ff, #0099cc);
            border: none;
            border-radius: 12px;
            color: #fff;
            font-size: 1.2rem;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.3s ease;
            text-transform: uppercase;
            letter-spacing: 2px;
        }
        
        .analyze-btn:hover {
            transform: translateY(-3px);
            box-shadow: 0 15px 40px rgba(0, 212, 255, 0.4);
        }
        
        .result-card {
            margin-top: 30px;
            padding: 30px;
            border-radius: 15px;
            text-align: center;
            display: none;
        }
        
        .result-card.show {
            display: block;
            animation: fadeIn 0.5s ease;
        }
        
        .result-potable {
            background: linear-gradient(135deg, rgba(0, 200, 83, 0.2), rgba(0, 230, 118, 0.1));
            border: 2px solid #00e676;
        }
        
        .result-not-potable {
            background: linear-gradient(135deg, rgba(244, 67, 54, 0.2), rgba(255, 87, 34, 0.1));
            border: 2px solid #f44336;
        }
        
        .result-icon {
            font-size: 4rem;
            margin-bottom: 15px;
        }
        
        .result-title {
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 10px;
        }
        
        .result-potable .result-title {
            color: #00e676;
        }
        
        .result-not-potable .result-title {
            color: #f44336;
        }
        
        .result-confidence {
            font-size: 1.2rem;
            color: #7eb8da;
        }
        
        .result-confidence span {
            color: #fff;
            font-weight: 700;
        }
        
        .error-message {
            background: rgba(244, 67, 54, 0.2);
            border: 1px solid #f44336;
            color: #ff8a80;
            padding: 15px;
            border-radius: 10px;
            text-align: center;
            margin-top: 20px;
            display: none;
        }
        
        .error-message.show {
            display: block;
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .loading {
            display: none;
            text-align: center;
            padding: 20px;
            color: #00d4ff;
        }
        
        .loading.show {
            display: block;
        }
        
        .water-drops {
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            pointer-events: none;
            overflow: hidden;
            z-index: -1;
        }
        
        .drop {
            position: absolute;
            bottom: -20px;
            width: 20px;
            height: 20px;
            background: rgba(0, 212, 255, 0.3);
            border-radius: 50%;
            animation: fall 10s linear infinite;
        }
        
        @keyframes fall {
            to {
                transform: translateY(-100vh);
            }
        }
    </style>
</head>
<body>
    <div class="water-drops">
        <div class="drop" style="left: 10%; animation-delay: 0s;"></div>
        <div class="drop" style="left: 30%; animation-delay: 2s;"></div>
        <div class="drop" style="left: 50%; animation-delay: 4s;"></div>
        <div class="drop" style="left: 70%; animation-delay: 1s;"></div>
        <div class="drop" style="left: 90%; animation-delay: 3s;"></div>
    </div>
    
    <div class="container">
        <div class="header">
            <h1>🌊 AquaGuard</h1>
            <p>AI-Powered Water Potability Analysis</p>
        </div>
        
        <div class="main-card">
            <div class="presets">
                <button class="preset-btn preset-clean" onclick="applyPreset('clean')">
                    ✅ Clean Water
                </button>
                <button class="preset-btn preset-average" onclick="applyPreset('average')">
                    ⚖️ Average
                </button>
                <button class="preset-btn preset-polluted" onclick="applyPreset('polluted')">
                    ⚠️ Polluted
                </button>
            </div>
            
            <form id="waterForm" onsubmit="analyzeWater(event)">
                <div class="form-grid">
                    <div class="form-group">
                        <label for="ph">pH Level (0-14)</label>
                        <input type="number" id="ph" name="ph" step="0.01" min="0" max="14" placeholder="e.g., 7.0" required>
                    </div>
                    <div class="form-group">
                        <label for="Hardness">Hardness (mg/L)</label>
                        <input type="number" id="Hardness" name="Hardness" step="0.01" min="0" placeholder="e.g., 150" required>
                    </div>
                    <div class="form-group">
                        <label for="Solids">Solids (mg/L)</label>
                        <input type="number" id="Solids" name="Solids" step="0.01" min="0" placeholder="e.g., 15000" required>
                    </div>
                    <div class="form-group">
                        <label for="Chloramines">Chloramines (mg/L)</label>
                        <input type="number" id="Chloramines" name="Chloramines" step="0.01" min="0" placeholder="e.g., 5" required>
                    </div>
                    <div class="form-group">
                        <label for="Sulfate">Sulfate (mg/L)</label>
                        <input type="number" id="Sulfate" name="Sulfate" step="0.01" min="0" placeholder="e.g., 300" required>
                    </div>
                    <div class="form-group">
                        <label for="Conductivity">Conductivity (μS/cm)</label>
                        <input type="number" id="Conductivity" name="Conductivity" step="0.01" min="0" placeholder="e.g., 400" required>
                    </div>
                    <div class="form-group">
                        <label for="Organic_carbon">Organic Carbon (mg/L)</label>
                        <input type="number" id="Organic_carbon" name="Organic_carbon" step="0.01" min="0" placeholder="e.g., 10" required>
                    </div>
                    <div class="form-group">
                        <label for="Trihalomethanes">Trihalomethanes (μg/L)</label>
                        <input type="number" id="Trihalomethanes" name="Trihalomethanes" step="0.01" min="0" placeholder="e.g., 50" required>
                    </div>
                    <div class="form-group">
                        <label for="Turbidity">Turbidity (NTU)</label>
                        <input type="number" id="Turbidity" name="Turbidity" step="0.01" min="0" placeholder="e.g., 3" required>
                    </div>
                </div>
                
                <button type="submit" class="analyze-btn">⚡ ANALYSE WATER SAMPLE</button>
            </form>
            
            <div class="loading" id="loading">
                <p>🔄 Analyzing water sample...</p>
            </div>
            
            <div class="error-message" id="errorMessage"></div>
            
            <div class="result-card" id="resultCard">
                <div class="result-icon" id="resultIcon"></div>
                <div class="result-title" id="resultTitle"></div>
                <div class="result-confidence" id="resultConfidence"></div>
            </div>
        </div>
    </div>
    
    <script>
        const presets = {
            clean: {
                ph: 7.2,
                Hardness: 120,
                Solids: 12000,
                Chloramines: 4.0,
                Sulfate: 250,
                Conductivity: 350,
                Organic_carbon: 8,
                Trihalomethanes: 40,
                Turbidity: 2.0
            },
            average: {
                ph: 6.5,
                Hardness: 180,
                Solids: 18000,
                Chloramines: 6.5,
                Sulfate: 320,
                Conductivity: 450,
                Organic_carbon: 15,
                Trihalomethanes: 60,
                Turbidity: 4.0
            },
            polluted: {
                ph: 4.5,
                Hardness: 300,
                Solids: 30000,
                Chloramines: 10.0,
                Sulfate: 420,
                Conductivity: 700,
                Organic_carbon: 25,
                Trihalomethanes: 100,
                Turbidity: 8.0
            }
        };
        
        function applyPreset(type) {
            const preset = presets[type];
            for (const [key, value] of Object.entries(preset)) {
                document.getElementById(key).value = value;
            }
            hideResult();
        }
        
        function hideResult() {
            document.getElementById('resultCard').classList.remove('show');
            document.getElementById('errorMessage').classList.remove('show');
        }
        
        async function analyzeWater(event) {
            event.preventDefault();
            
            hideResult();
            document.getElementById('loading').classList.add('show');
            
            const formData = new FormData(document.getElementById('waterForm'));
            const data = {};
            
            for (const [key, value] of formData.entries()) {
                data[key] = parseFloat(value);
            }
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify(data)
                });
                
                const result = await response.json();
                
                document.getElementById('loading').classList.remove('show');
                
                if (result.error) {
                    document.getElementById('errorMessage').textContent = result.error;
                    document.getElementById('errorMessage').classList.add('show');
                    return;
                }
                
                const resultCard = document.getElementById('resultCard');
                resultCard.classList.remove('result-potable', 'result-not-potable');
                
                if (result.prediction === 'POTABLE') {
                    resultCard.classList.add('result-potable');
                    document.getElementById('resultIcon').textContent = '✅';
                    document.getElementById('resultTitle').textContent = '🌊 POTABLE';
                } else {
                    resultCard.classList.add('result-not-potable');
                    document.getElementById('resultIcon').textContent = '⛔';
                    document.getElementById('resultTitle').textContent = '⚠️ NOT POTABLE';
                }
                
                document.getElementById('resultConfidence').innerHTML = 
                    `Confidence: <span>${result.confidence.toFixed(1)}%</span>`;
                
                resultCard.classList.add('show');
                
            } catch (error) {
                document.getElementById('loading').classList.remove('show');
                document.getElementById('errorMessage').textContent = 'An error occurred. Please try again.';
                document.getElementById('errorMessage').classList.add('show');
            }
        }
    </script>
</body>
</html>
'''


@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)


@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests."""
    if model is None:
        return jsonify({'error': 'Model not loaded. Please run train_model.py first.'}), 500
    
    try:
        data = request.get_json()
        
        # Extract features in correct order
        features = []
        for feature in FEATURES:
            if feature not in data:
                return jsonify({'error': f'Missing feature: {feature}'}), 400
            features.append(float(data[feature]))
        
        # Make prediction
        prediction, confidence = predict_potability(features)
        
        return jsonify({
            'prediction': prediction,
            'confidence': confidence
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'running',
        'model_loaded': model is not None
    })


if __name__ == '__main__':
    # Try to load model
    if load_model():
        print("✅ Model loaded successfully!")
        if model_meta:
            print(f"📊 Model Type: {model_meta.get('model_type', 'Unknown')}")
            print(f"📈 Metrics: {model_meta.get('metrics', {})}")
    else:
        print("⚠️ Model not found! Please run train_model.py first.")
    
    print("\n🌊 Starting AquaGuard Web Application...")
    print("📍 Open http://localhost:5000 in your browser")
    app.run(debug=True, port=5000)
