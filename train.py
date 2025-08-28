"""
Training script: generate synthetic text data, train a scikit-learn pipeline, log metrics & model to MLflow,
and save a local model artifact (joblib).
"""
import argparse
import os
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

def generate_data(n=1000, seed=42):
    rng = np.random.default_rng(seed)
    texts = []
    labels = []
    for i in range(n):
        if rng.random() > 0.5:
            texts.append("good nice excellent happy positive awesome")
            labels.append(1)
        else:
            texts.append("bad terrible awful sad negative poor")
            labels.append(0)
    return pd.DataFrame({"text":texts,"label":labels})

def main(out_dir: str, tracking_uri: str | None = None):
    os.makedirs(out_dir, exist_ok=True)
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    df = generate_data(1000)
    X_train, X_test, y_train, y_test = train_test_split(df["text"], df["label"], test_size=0.2, random_state=42)

    pipe = Pipeline([("vect", CountVectorizer()), ("clf", LogisticRegression(max_iter=200))])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print("Accuracy:", acc)

    with mlflow.start_run() as run:
        mlflow.log_metric("accuracy", float(acc))
        mlflow.sklearn.log_model(pipe, "model")
        mlflow.set_tag("framework", "scikit-learn")
        run_id = run.info.run_id

    # save locally too
    model_path = os.path.join(out_dir, "model.pkl")
    joblib.dump(pipe, model_path)
    print(f"Model saved to {model_path}, run_id={run_id}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="models")
    parser.add_argument("--tracking-uri", type=str, default=None)
    args = parser.parse_args()
    main(args.out, args.tracking_uri)
