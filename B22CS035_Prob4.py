
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


# 1. Load and Prepare Dataset

def load_dataset(filename):

    df = pd.read_csv(filename)

    # Filter only sports and politics
    sports_df = df[df["tags"].str.contains("sports", case=False, na=False)]
    politics_df = df[df["tags"].str.contains("politics", case=False, na=False)]

    # Remove overlap
    sports_only = sports_df[~sports_df.index.isin(politics_df.index)]
    politics_only = politics_df[~politics_df.index.isin(sports_df.index)]

    sports_only = sports_only[["description"]].copy()
    sports_only["label"] = 0  # SPORTS

    politics_only = politics_only[["description"]].copy()
    politics_only["label"] = 1  # POLITICS

    data = pd.concat([sports_only, politics_only]).reset_index(drop=True)

    print("Dataset Loaded")
    print("Total documents:", len(data))
    print("Sports:", sum(data["label"] == 0))
    print("Politics:", sum(data["label"] == 1))

    return data



# 2. Train and Evaluate Models


def evaluate_model(name, model, X_train, X_test, y_train, y_test):

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)

    print("\n----------------------------------------")
    print("Model:", name)
    print("----------------------------------------")
    print("Accuracy :", round(float(accuracy) * 100, 2), "%")
    print("Precision:", round(float(precision) * 100, 2), "%")
    print("Recall   :", round(float(recall) * 100, 2), "%")
    print("F1-Score :", round(float(f1) * 100, 2), "%")
    print("Confusion Matrix:")
    print(cm)

    return accuracy, f1


# 3. Main Execution

def main():

    data = load_dataset("BBC news dataset.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        data["description"],
        data["label"],
        test_size=0.2,
        random_state=42,
        stratify=data["label"]
    )

    print("\nTrain size:", len(X_train))
    print("Test size :", len(X_test))

    # Feature extraction using TF-IDF
    vectorizer = TfidfVectorizer(stop_words="english")
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    print("\nTF-IDF Feature Size:", X_train_tfidf.shape[1])

    # Define models
    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Linear SVM": LinearSVC()
    }

    results = {}

    # Train & Evaluate
    for name, model in models.items():
        acc, f1 = evaluate_model(name, model,
                                 X_train_tfidf, X_test_tfidf,
                                 y_train, y_test)
        results[name] = {"Accuracy": acc, "F1": f1}


    print("\n========================================")
    print("MODEL COMPARISON SUMMARY")
    print("========================================")

    for model_name, metrics in results.items():
        print(f"{model_name:20s}  Accuracy: {metrics['Accuracy']*100:.2f}%  "
              f"F1: {metrics['F1']*100:.2f}%")

    best_model = max(results, key=lambda x: results[x]["F1"])
    print("\nBest Performing Model:", best_model)


if __name__ == "__main__":
    main()
