import pickle

# Load Model
with open("models/model.pkl", "rb") as file:
    model = pickle.load(file)

# Load Vectorizer
with open("models/vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

resume_text = """
Python
Machine Learning
Deep Learning
TensorFlow
Pandas
NumPy
SQL
"""

resume_vector = vectorizer.transform([resume_text])

prediction = model.predict(resume_vector)

print("Predicted Category:", prediction[0])