import os
import pickle

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def main():
    repo_root = os.path.dirname(__file__)
    data_path = os.path.join(repo_root, "datasets", "resume_dataset.csv")
    models_dir = os.path.join(repo_root, "models")
    os.makedirs(models_dir, exist_ok=True)

    df = pd.read_csv(data_path)

    X = df['Resume'].astype(str)
    y = df['Category'].astype(str)

    vectorizer = TfidfVectorizer(stop_words='english')
    X_vect = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_vect, y, test_size=0.2, random_state=42)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Training complete — test accuracy: {acc:.3f}")

    # Save model and vectorizer
    with open(os.path.join(models_dir, "model.pkl"), "wb") as f:
        pickle.dump(clf, f)

    with open(os.path.join(models_dir, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)

    print(f"Saved model to {os.path.join(models_dir, 'model.pkl')}")
    print(f"Saved vectorizer to {os.path.join(models_dir, 'vectorizer.pkl')}")


if __name__ == '__main__':
    main()
