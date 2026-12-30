
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from src.preprocessing import clean_text

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "reviews.csv"
MODEL_PATH = ROOT / "models" / "sentiment_pipeline.joblib"
REPORT_PATH = ROOT / "reports" / "evaluation.txt"

def main():
    df = pd.read_csv(DATA_PATH)
    df["review_text"] = df["review_text"].fillna("").astype(str)
    df = df[df["review_text"].str.strip().ne("")]
    X = df["review_text"].apply(clean_text)
    y = df["sentiment"].str.lower()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=12000, min_df=1)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    scores = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision (macro)": precision_score(y_test, pred, average="macro", zero_division=0),
        "Recall (macro)": recall_score(y_test, pred, average="macro", zero_division=0),
        "F1-score (macro)": f1_score(y_test, pred, average="macro", zero_division=0)
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    REPORT_PATH.parent.mkdir(exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("AI-Powered Sentiment Analysis - Evaluation Report\\n")
        f.write(f"Dataset rows: {len(df)} | Train: {len(X_train)} | Test: {len(X_test)}\\n\\n")
        for name, value in scores.items():
            f.write(f"{name}: {value:.4f}\\n")
        f.write("\\nConfusion Matrix (rows=actual, columns=predicted; negative, positive):\\n")
        f.write(str(confusion_matrix(y_test, pred, labels=["negative", "positive"])))
        f.write("\\n\\nClassification Report:\\n")
        f.write(classification_report(y_test, pred, zero_division=0))
    print("Model saved:", MODEL_PATH)
    print(scores)
    print(classification_report(y_test, pred, zero_division=0))

if __name__ == "__main__":
    main()
