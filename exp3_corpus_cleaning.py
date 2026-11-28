"""Experiment 3: Corpus Cleaning Techniques
lowercasing, tokenization, spelling correction (edit distance 1, proper nouns kept),
stop word removal, Porter stemming, POS-aware lemmatization.
Reads input.txt, writes output.txt   (run: python exp3_corpus_cleaning.py)
"""
import string
import sys
from collections import Counter

import nltk
from nltk import pos_tag, sent_tokenize, word_tokenize
from nltk.corpus import brown, stopwords, wordnet, words
from nltk.stem import PorterStemmer, WordNetLemmatizer

for pkg in ["punkt", "punkt_tab", "averaged_perceptron_tagger",
            "averaged_perceptron_tagger_eng", "stopwords", "wordnet",
            "omw-1.4", "words", "brown"]:
    nltk.download(pkg, quiet=True)

LETTERS = string.ascii_lowercase
STOP = set(stopwords.words("english"))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()


# ---------- vocabulary & spelling correction ----------
def build_vocab():
    freq = Counter(w.lower() for w in brown.words() if w.isalpha())
    vocab = {w.lower() for w in words.words() if w.isalpha() and len(w) > 1}
    vocab |= {"a", "i"}
    vocab |= {w for w, c in freq.items() if c >= 3}
    return vocab, freq


VOCAB, FREQ = build_vocab()


def edits1(word):
    """All strings at edit distance 1: insert, delete, substitute
    (+ adjacent transposition, e.g. 'teh' -> 'the')."""
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = [L + R[1:] for L, R in splits if R]
    inserts = [L + c + R for L, R in splits for c in LETTERS]
    subs = [L + c + R[1:] for L, R in splits if R for c in LETTERS]
    swaps = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
    return set(deletes + inserts + subs + swaps)


def correct_word(word):
    if word in VOCAB:
        return word
    candidates = edits1(word) & VOCAB
    if not candidates:
        return word
    return max(candidates, key=lambda c: FREQ.get(c, 0))


# ---------- helpers ----------
def wn_pos(tag):
    return {"J": wordnet.ADJ, "V": wordnet.VERB,
            "N": wordnet.NOUN, "R": wordnet.ADV}.get(tag[0], wordnet.NOUN)


def clean_text(text):
    result = {"lower": [], "tokens": [], "corrected": [], "no_stop": [],
              "stemmed": [], "lemmatized": []}
    for sent in sent_tokenize(text):
        tokens = word_tokenize(sent)
        tagged = pos_tag(tokens)                    # tag BEFORE lowercasing
        result["lower"].append(sent.lower())
        result["tokens"].extend(t.lower() for t in tokens)

        for tok, tag in tagged:
            low = tok.lower()
            if not low.isalpha():                   # punctuation / numbers
                continue
            if tag in ("NNP", "NNPS") and low not in VOCAB:
                fixed = tok                          # keep proper nouns
            else:
                fixed = correct_word(low)
            result["corrected"].append(fixed)
            if fixed.lower() in STOP:
                continue
            result["no_stop"].append(fixed)
            result["stemmed"].append(stemmer.stem(fixed.lower()))
            result["lemmatized"].append(
                lemmatizer.lemmatize(fixed.lower(), wn_pos(tag)))
    return result


def main():
    in_path = "input.txt"
    out_path = "output.txt"
    with open(in_path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    r = clean_text(text)
    with open(out_path, "w", encoding="utf-8") as out:
        out.write("1. LOWERCASED:\n" + "\n".join(r["lower"]) + "\n\n")
        out.write("2. TOKENS:\n" + " | ".join(r["tokens"]) + "\n\n")
        out.write("3. SPELLING CORRECTED:\n" + " ".join(r["corrected"]) + "\n\n")
        out.write("4. STOP WORDS REMOVED:\n" + " ".join(r["no_stop"]) + "\n\n")
        out.write("5. STEMMED (Porter):\n" + " ".join(r["stemmed"]) + "\n\n")
        out.write("6. LEMMATIZED (final cleaned text):\n" + " ".join(r["lemmatized"]) + "\n")
    print("Final cleaned text:\n", " ".join(r["lemmatized"]))
    print(f"\nAll stages written to {out_path}")


if __name__ == "__main__":
    main()