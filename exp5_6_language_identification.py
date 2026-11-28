"""Experiments 5 & 6: Language Identification
Bag-of-words (CountVectorizer) + Naive Bayes / Logistic Regression / Random Forest,
evaluated with Cohen's Kappa; word-level vs character n-gram features compared.

Files:
  dataset.csv : TRAINING data with a text column and a language-label column
                (e.g. Kaggle "Language Identification": columns 'Text','language')
  input.txt   : sentences whose language you want identified (one per line)
  output.txt  : evaluation results + predicted language for every line of input.txt
Run: python exp5_6_language_identification.py [dataset.csv] [--skip-rf]
"""
import argparse

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

INPUT_FILE = "input.txt"
OUTPUT_FILE = "output.txt"
TEXT_NAMES = ["text", "sentence", "content", "tweet"]
LABEL_NAMES = ["language", "label", "lang", "class", "category"]


def load_data(path):
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8")
    cols = {c.lower().strip(): c for c in df.columns}
    tcol = next((cols[n] for n in TEXT_NAMES if n in cols), df.columns[0])
    lcol = next((cols[n] for n in LABEL_NAMES if n in cols), df.columns[1])
    df = df[[tcol, lcol]].dropna()
    df.columns = ["text", "label"]
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    df = df[df["text"] != ""].drop_duplicates()
    return df, f"Loaded {len(df)} rows, {df['label'].nunique()} languages (text='{tcol}', label='{lcol}')"


def get_models(skip_rf):
    models = {
        "NaiveBayes": MultinomialNB(alpha=0.1),
        "LogisticRegression": LogisticRegression(max_iter=1000),
    }
    if not skip_rf:
        models["RandomForest"] = RandomForestClassifier(
            n_estimators=100, n_jobs=-1, random_state=42)
    return models


def run(df, skip_rf, log):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])

    vectorizers = {
        "word BoW": lambda: CountVectorizer(lowercase=True),
        "char 1-3 gram BoW": lambda: CountVectorizer(
            lowercase=True, analyzer="char_wb", ngram_range=(1, 3)),
    }
    results, fitted = [], {}
    for vname, vfactory in vectorizers.items():
        vec = vfactory()
        Xtr = vec.fit_transform(X_train)     # fit_transform on training data
        Xte = vec.transform(X_test)          # transform on testing data
        for mname, model in get_models(skip_rf).items():
            model.fit(Xtr, y_train)
            pred = model.predict(Xte)
            acc = accuracy_score(y_test, pred)
            kappa = cohen_kappa_score(y_test, pred)
            results.append((vname, mname, acc, kappa))
            fitted[(vname, mname)] = (vec, model, pred)
            log(f"{vname:18s} | {mname:19s} | accuracy={acc:.4f} | kappa={kappa:.4f}")

    best = max(results, key=lambda r: r[3])
    log(f"\nBest system: {best[0]} + {best[1]} (kappa={best[3]:.4f})\n")
    vec, model, pred = fitted[(best[0], best[1])]
    log(classification_report(y_test, pred, zero_division=0))
    return vec, model


def predict(vec, model, text):
    X = vec.transform([text])
    if X.nnz == 0:                      # no known word/character -> unknown
        return "unknown"
    return model.predict(X)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default="dataset.csv")
    ap.add_argument("--skip-rf", action="store_true", help="skip slow Random Forest")
    args = ap.parse_args()

    lines = []

    def log(msg):
        print(msg)
        lines.append(msg)

    df, info = load_data(args.dataset)
    log(info + "\n")
    vec, model = run(df, args.skip_rf, log)

    with open(INPUT_FILE, encoding="utf-8") as f:
        texts = [l.strip() for l in f if l.strip()]
    log("===== PREDICTIONS (input.txt) =====")
    for t in texts:
        log(f"{predict(vec, model, t)}\t{t}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")
    print(f"\nResults written to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()