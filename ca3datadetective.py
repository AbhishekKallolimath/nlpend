# -*- coding: utf-8 -*-
"""
Data Detective - classify each name as First / Middle / Last.
Metric: Quadratic Weighted Kappa  (First=0, Middle=1, Last=2)

Run:  python solve.py train.txt 20241COM0027.txt
      python solve.py train.txt 20241COM0027.txt --cv     (also prints a CV estimate)
Needs: numpy, scipy, scikit-learn
"""
import os, sys, collections, warnings
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
TRAIN_FILE = ARGS[0] if len(ARGS) > 0 else "train.txt"
TEST_FILE = ARGS[1] if len(ARGS) > 1 else "20241COM0027.txt"
ROLL = os.path.splitext(os.path.basename(TEST_FILE))[0].upper()    
OUT_FILE = ROLL + "_output.txt"
CLASSES = ["First", "Middle", "Last"]
CID = {"first": 0, "middle": 1, "last": 2}
LOOKUP_ALPHA = 0.25      # smaller = trust a name's label in train.txt more


# ----------------------------------------------------------------- io
def read_text(path):
    raw = open(path, "rb").read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    if raw[:3] == b"\xef\xbb\xbf":
        return raw.decode("utf-8-sig")
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass


def clean(s):
    for ch in ("\ufeff", "\x00", "\u00ff", "\u00fe", "\r"):     # stray BOM garbage
        s = s.replace(ch, "")
    return s.strip()


def load_train(path):
    names, labels = [], []
    for line in read_text(path).splitlines():
        line = line.strip("\ufeff\r\n ")
        if not line:
            continue
        parts = line.split("\t") if "\t" in line else line.rsplit(None, 1)
        if len(parts) < 2 or parts[-1].strip().lower() not in CID:
            continue
        names.append(clean(parts[0]))
        labels.append(CID[parts[-1].strip().lower()])
    return names, np.array(labels)


def load_test(path):
    return [clean(l) for l in read_text(path).splitlines()]


# ------------------------------------------------- unlabeled-corpus features
class Corpus(object):
    """Statistics over every name we have seen (train + test, no labels used)."""
    def __init__(self, train_names, test_names):
        self.cnt = collections.Counter(n.upper() for n in train_names + test_names)
        self.vocab = set(self.cnt)
        self.pref, self.suf = collections.defaultdict(set), collections.defaultdict(set)
        for w in self.vocab:
            for k in (3, 4, 5):
                self.pref[(k, w[:k])].add(w)
            for k in (3, 4):
                self.suf[(k, w[-k:])].add(w)

    def feat(self, n):
        n = n.upper()
        oth = self.cnt.get(n, 1) - 1                      # other occurrences of this name
        f = [np.log1p(oth), float(oth >= 1), len(n) / 10.0]
        for k in (3, 4, 5):
            f.append(np.log1p(len(self.pref[(k, n[:k])]) - 1) if len(n) >= k else 0.0)
        for k in (3, 4):
            f.append(np.log1p(len(self.suf[(k, n[-k:])]) - 1) if len(n) >= k else 0.0)
        f.append(float(any((n + s) in self.vocab for s in "AHUIE")))
        f.append(float(len(n) > 3 and any((n[:-1] + c) in self.vocab and (n[:-1] + c) != n
                                          for c in "AHUIEYS")))
        return f


# --------------------------------------------------------------- model
def fit_predict(tr_names, tr_y, tgt_names, corpus):
    """Ensemble of char-n-gram logistic regressions -> P(First, Middle, Last)."""
    tr_up = [n.upper() for n in tr_names]
    tg_up = [n.upper() for n in tgt_names]
    Utr = np.array([corpus.feat(n) for n in tr_names])
    Utg = np.array([corpus.feat(n) for n in tgt_names])
    mu, sd = Utr.mean(0), Utr.std(0) + 1e-6
    Utr, Utg = (Utr - mu) / sd * 0.3, (Utg - mu) / sd * 0.3
    P = np.zeros((len(tg_up), 3))
    n_models = 0
    for ngr in ((2, 4), (1, 5)):
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngr, sublinear_tf=True)
        A = hstack([vec.fit_transform(tr_up), csr_matrix(Utr)]).tocsr()
        B = hstack([vec.transform(tg_up), csr_matrix(Utg)]).tocsr()
        for cw, C in ((None, 3.0), ("balanced", 3.0)):
            m = LogisticRegression(C=C, max_iter=5000, class_weight=cw).fit(A, tr_y)
            P += m.predict_proba(B)
            n_models += 1
    return P / n_models


# ------------------------------------------------ QWK-optimal decoding
W = np.array([[(i - j) ** 2 for j in range(3)] for i in range(3)], float)


def qwk_from(O):
    tot = O.sum()
    E = np.outer(O.sum(1), O.sum(0)) / tot
    den = (W * E).sum()
    return 1.0 - (W * O).sum() / den if den > 0 else 0.0


def decode(M, iters=15, seed=0):
    """Choose labels that maximise the expected QWK given per-row class probabilities M."""
    n = len(M)
    pred = M.argmax(1).copy()
    O = np.zeros((3, 3))
    for i in range(3):
        O[i] = M[pred == i].sum(0)
    best = qwk_from(O)
    rng = np.random.RandomState(seed)
    for _ in range(iters):
        changed = False
        for i in rng.permutation(n):
            a = pred[i]
            O[a] -= M[i]
            bk, bs = a, -9.0
            for k in range(3):
                O[k] += M[i]
                s = qwk_from(O)
                O[k] -= M[i]
                if s > bs + 1e-12:
                    bs, bk = s, k
            O[bk] += M[i]
            if bk != a:
                pred[i] = bk
                changed = True
            best = bs
        if not changed:
            break
    return pred, best


# ------------------------- duplicate-name constraint + train lookup -> marginals
def row_marginals(test_names, P_model, tr_names, tr_y):
    """
    * the same string repeated k times in the test file carries k DIFFERENT classes
      (train.txt and the test file both contain every (name, class) pair at most once)
    * a name that is also present in train.txt very likely keeps its train label
    """
    lab = collections.defaultdict(lambda: np.zeros(3))
    for n, c in zip(tr_names, tr_y):
        lab[n.upper()][c] += 1
    groups = collections.OrderedDict()
    for i, n in enumerate(test_names):
        groups.setdefault(n, []).append(i)
    M = np.zeros((len(test_names), 3))
    for n, idx in groups.items():
        p = P_model[idx[0]]
        if n.upper() in lab:
            c = lab[n.upper()]
            q = (c + LOOKUP_ALPHA * p) / (c.sum() + LOOKUP_ALPHA)
        else:
            q = p
        q = q / q.sum()
        k = len(idx)
        if k == 1 or k > 3:
            marg = q
        elif k == 3:
            marg = np.ones(3) / 3.0
        else:                                              # k == 2 : pick 2 distinct classes
            ws = {(0, 1): q[0] * q[1], (0, 2): q[0] * q[2], (1, 2): q[1] * q[2]}
            z = sum(ws.values())
            marg = np.zeros(3)
            for (a, b), w in ws.items():
                marg[a] += w / z / 2.0
                marg[b] += w / z / 2.0
        M[idx] = marg
    return M


# ------------------------------------------------------------------ main
def cross_val(tr_names, tr_y, corpus):
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import cohen_kappa_score
    ids = {n: i for i, n in enumerate(sorted(set(x.upper() for x in tr_names)))}
    g = np.array([ids[x.upper()] for x in tr_names])
    arr = np.array(tr_names, dtype=object)
    P = np.zeros((len(tr_y), 3))
    for a, b in GroupKFold(5).split(arr, tr_y, g):
        P[b] = fit_predict(list(arr[a]), tr_y[a], list(arr[b]), corpus)
    pred, _ = decode(P)
    print("CV (names unseen)  argmax QWK = %.3f | decoded QWK = %.3f | acc = %.3f" % (
        cohen_kappa_score(tr_y, P.argmax(1), weights="quadratic"),
        cohen_kappa_score(tr_y, pred, weights="quadratic"), (pred == tr_y).mean()))


def main():
    tr_names, tr_y = load_train(TRAIN_FILE)
    test_names = load_test(TEST_FILE)
    print("train rows: %d | test rows: %d" % (len(tr_names), len(test_names)))
    corpus = Corpus(tr_names, test_names)
    if "--cv" in sys.argv:
        cross_val(tr_names, tr_y, corpus)

    P = fit_predict(tr_names, tr_y, test_names, corpus)
    M = row_marginals(test_names, P, tr_names, tr_y)
    pred, exp_qwk = decode(M)

    with open(OUT_FILE, "w") as f:
        f.write(ROLL + "\n")
        for c in pred:
            f.write(CLASSES[c] + "\n")
    cnt = collections.Counter(CLASSES[c] for c in pred)
    print("expected QWK (model estimate): %.3f" % exp_qwk)
    print("predicted:", dict(cnt))
    print("wrote %s  (1 roll-number line + %d class lines)" % (OUT_FILE, len(pred)))


if __name__ == "__main__":
    main()