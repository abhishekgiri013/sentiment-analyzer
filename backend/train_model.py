import pandas as pd
import pickle
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ── 1. Load dataset ──────────────────────────────────────
# Download IMDB dataset from:
# https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
# Save as "IMDB Dataset.csv" in the backend folder

df = pd.read_csv("IMDB Dataset.csv")
print(f"Dataset loaded: {len(df)} rows")
print(df.head(3))

# ── 2. Clean the text ────────────────────────────────────
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = text.split()
    words = [w for w in words if w not in stop_words and len(w) > 2]
    return ' '.join(words)

df['cleaned'] = df['review'].apply(clean_text)
print("Text cleaning done!")

# ── 3. Convert labels to numbers ─────────────────────────
# "positive" → 1,  "negative" → 0
df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})

# ── 4. TF-IDF vectorization ──────────────────────────────
# Converts text into numbers the ML model can understand
vectorizer = TfidfVectorizer(max_features=50000, ngram_range=(1,2), min_df=2)
X = vectorizer.fit_transform(df['cleaned'])
y = df['label']

# ── 5. Split into train/test sets ────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training on {X_train.shape[0]} samples, testing on {X_test.shape[0]}")

# ── 6. Train Naive Bayes model ───────────────────────────
model = MultinomialNB()
model.fit(X_train, y_train)

# ── 7. Evaluate accuracy ─────────────────────────────────
predictions = model.predict(X_test)
acc = accuracy_score(y_test, predictions)
print(f"Accuracy: {acc * 100:.2f}%")  # Should be around 85-88%

# ── 8. Save model and vectorizer to disk ─────────────────
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("Model saved as model.pkl and vectorizer.pkl!")