import pickle

# Load trained files
with open("models/model.pkl", "rb") as file:
    model = pickle.load(file)

with open("models/vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

print("\n===== Resume Screening System =====\n")

resume = input("Paste Resume Skills: ")

resume_vector = vectorizer.transform([resume])

prediction = model.predict(resume_vector)

print("\nRecommended Job Role:")
print(prediction[0])