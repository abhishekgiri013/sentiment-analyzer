from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import re
import os
import nltk
from nltk.corpus import stopwords

app = Flask(__name__)
CORS(app)

# Load model and vectorizer using absolute path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, 'model.pkl'), 'rb') as f:
    model = pickle.load(f)

with open(os.path.join(BASE_DIR, 'vectorizer.pkl'), 'rb') as f:
    vectorizer = pickle.load(f)

print("Model loaded successfully!")

stop_words = set(stopwords.words('english'))

# ── MUST be identical to train_model.py ──────────────────
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = text.split()
    words = [w for w in words if w not in stop_words and len(w) > 2]
    return ' '.join(words)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get('text', '')

    if not text.strip():
        return jsonify({'error': 'No text provided'}), 400

    cleaned = clean_text(text)
    print(f"Cleaned text: {cleaned}")  # debug

    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    confidence = model.predict_proba(vectorized)[0]

    result = 'positive' if prediction == 1 else 'negative'
    score = round(float(max(confidence)) * 100, 1)

    print(f"Prediction: {result}, Confidence: {score}%")  # debug

    return jsonify({
        'sentiment': result,
        'confidence': score,
        'label': '😊 Positive' if result == 'positive' else '😞 Negative'
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'running'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)