"""
server.py — Climate Visibility Predictor
Run: python server.py
Then open: http://localhost:5000
"""

from flask import Flask, request, jsonify, send_from_directory
import pandas as pd
import joblib
import os

app = Flask(__name__, static_folder='.')

# ── Load model once at startup ──────────────────────────────────────────────
MODEL_PATH = 'visibility_model.pkl'

if not os.path.exists(MODEL_PATH):
    print(f"\n⚠️  '{MODEL_PATH}' not found!")
    print("   Please run the Jupyter notebook (train_visibility.ipynb) first")
    print("   to generate the model file, then re-run this server.\n")
    model = None
else:
    model = joblib.load(MODEL_PATH)
    print(f"✅  Model loaded from '{MODEL_PATH}'")


# ── Serve the HTML page ─────────────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory('.', 'index.html')


# ── Prediction endpoint ─────────────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded. Run the notebook first.'}), 500

    data = request.get_json()

    try:
        input_df = pd.DataFrame([{
            'Temperature (C)':      float(data['temperature']),
            'Humidity':             float(data['humidity']),
            'Wind Speed (km/h)':    float(data['wind_speed']),
            'Wind Bearing (degrees)': float(data['wind_bearing']),
            'Pressure (millibars)': float(data['pressure']),
        }])
    except (KeyError, ValueError) as e:
        return jsonify({'error': f'Invalid input: {e}'}), 400

    prediction = float(model.predict(input_df)[0])
    prediction = max(0.1, min(15.0, prediction))   # clamp to sane range

    return jsonify({'visibility_km': round(prediction, 3)})


# ── Run ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n🌤  Climate Visibility Predictor")
    print("   Open http://localhost:5000 in your browser\n")
    app.run(debug=False, port=5000)
