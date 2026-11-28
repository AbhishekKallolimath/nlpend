"""
Sentiment (1-5) classifier: TF-IDF word 1-3 grams -> Logistic Regression + Complement NB blend.

Folder layout expected (edit the paths below if yours differ):
    train.tsv          training data: "<review>\t<score>" per line, no header
    test/              test files named by roll number, e.g. 20241COM0001.txt
    output/            one prediction file per test file, with the SAME file name

Run:  python sentiment.py
"""
import os, glob
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error

# ----------------------------- CONFIG ---------------------------------
TRAIN_PATH  = "train.tsv"
TEST_DIR    = "test"
OUTPUT_DIR  = "output"
RUN_VALIDATION = True                 # prints accuracy on a 10% hold-out first
W_LR = 0.4                            # blend weight: 0.4*LogReg + 0.6*NB (tuned)
# -----------------------------------------------------------------------


def load_train(path):
    """Robust reader: reviews contain quotes/commas, so don't use read_csv defaults.
    The score is whatever follows the LAST tab on each line."""
    texts, labels = [], []
    with open(path, encoding="utf-8", errors="ignore", newline="") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if "\t" not in line:
                continue
            text, y = line.rsplit("\t", 1)
            y = y.strip()
            if y in ("1", "2", "3", "4", "5"):
                texts.append(text.strip())
                labels.append(int(y))
    return texts, np.array(labels)


def list_test_files(folder):
    files = [p for p in sorted(glob.glob(os.path.join(folder, "*")))
             if os.path.isfile(p) and not os.path.basename(p).startswith(".")]
    if not files:
        raise FileNotFoundError(f"No file found in '{folder}'")
    return files


def read_lines(path):
    lines = []
    with open(path, encoding="utf-8", errors="ignore", newline="") as f:
        for line in f:
            lines.append(line.rstrip("\r\n"))   # keep blank lines -> output stays line-aligned
    return lines


def fit_models(texts, y):
    vec = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=600000,
                          sublinear_tf=True, strip_accents="unicode")
    X = vec.fit_transform(texts)
    lr = LogisticRegression(C=4, max_iter=200).fit(X, y)
    nb = ComplementNB(alpha=0.3).fit(X, y)
    return vec, lr, nb


def predict(vec, lr, nb, texts):
    X = vec.transform(texts)
    p = W_LR * lr.predict_proba(X) + (1 - W_LR) * nb.predict_proba(X)
    return lr.classes_[p.argmax(1)]


if __name__ == "__main__":
    texts, y = load_train(TRAIN_PATH)
    print(f"Loaded {len(texts)} training reviews. Class counts:",
          dict(zip(*np.unique(y, return_counts=True))))

    if RUN_VALIDATION:
        a, b, ya, yb = train_test_split(texts, y, test_size=0.1, random_state=0, stratify=y)
        m = fit_models(a, ya)
        pr = predict(*m, b)
        print(f"Hold-out accuracy: {accuracy_score(yb, pr):.4f} | "
              f"RMSE: {mean_squared_error(yb, pr) ** 0.5:.4f}")

    # Final model: train on ALL labelled data
    vec, lr, nb = fit_models(texts, y)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for path in list_test_files(TEST_DIR):
        test_lines = read_lines(path)
        preds = predict(vec, lr, nb, [t if t.strip() else "ok" for t in test_lines])
        name = os.path.basename(path)                      # e.g. 20241COM0001.txt
        roll = os.path.splitext(name)[0]                   # e.g. 20241COM0001
        out = os.path.join(OUTPUT_DIR, name)               # same file name as input
        with open(out, "w") as f:
            f.write(roll + "\n")                           # first line = roll number
            f.write("\n".join(str(int(p)) for p in preds) + "\n")
        print(f"{os.path.basename(path)}: {len(preds)} predictions -> {out}")