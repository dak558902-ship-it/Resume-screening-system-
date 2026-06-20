import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv("dataset/resume_dataset.csv")

X = df["Resume"]
y = df["Category"]

# Convert Text to Numerical Features
vectorizer = TfidfVectorizer(stop_words='english')

X_vectorized = vectorizer.fit_transform(X)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = LogisticRegression()

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# Save Model
with open("models/model.pkl", "wb") as file:
    pickle.dump(model, file)

# Save Vectorizer
with open("models/vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)

print("Model Saved Successfully!")