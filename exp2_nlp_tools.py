"""Experiment 2: Introduction to NLP Tools (NLTK + spaCy)
Reads input.txt, writes output.txt   (run: python exp2_nlp_tools.py)
"""
import sys
from collections import Counter

import nltk
import spacy
from nltk import pos_tag, sent_tokenize, word_tokenize

for pkg in ["punkt", "punkt_tab", "averaged_perceptron_tagger",
            "averaged_perceptron_tagger_eng"]:
    nltk.download(pkg, quiet=True)


def load_spacy(name="en_core_web_sm"):
    try:
        return spacy.load(name)
    except OSError:
        from spacy.cli import download
        download(name)
        return spacy.load(name)


def nltk_category(tag):
    if tag.startswith("NN"):
        return "Nouns"
    if tag.startswith("VB"):
        return "Verbs"
    if tag.startswith("JJ"):
        return "Adjectives"
    if tag.startswith("RB"):
        return "Adverbs"
    return None


def nltk_analysis(text):
    sentences = sent_tokenize(text)
    tokens = word_tokenize(text)
    tagged = pos_tag(tokens)
    cats = {"Nouns": [], "Verbs": [], "Adjectives": [], "Adverbs": []}
    for w, t in tagged:
        c = nltk_category(t)
        if c:
            cats[c].append(w)
    return sentences, tokens, tagged, cats


def spacy_analysis(nlp, text):
    doc = nlp(text)
    cats = {"Nouns": [], "Verbs": [], "Adjectives": [], "Adverbs": []}
    m = {"NOUN": "Nouns", "PROPN": "Nouns", "VERB": "Verbs", "AUX": "Verbs",
         "ADJ": "Adjectives", "ADV": "Adverbs"}
    for t in doc:
        if t.pos_ in m:
            cats[m[t.pos_]].append(t.text)
    return doc, cats


def main():
    in_path = "input.txt"
    out_path = "output.txt"
    with open(in_path, encoding="utf-8", errors="replace") as f:
        text = f.read()

    sentences, tokens, tagged, n_cats = nltk_analysis(text)
    nlp = load_spacy()
    doc, s_cats = spacy_analysis(nlp, text)

    with open(out_path, "w", encoding="utf-8") as out:
        out.write("===== NLTK =====\n")
        out.write(f"Number of sentences: {len(sentences)}\n")
        out.write(f"Number of word tokens: {len(tokens)}\n")
        for c, ws in n_cats.items():
            out.write(f"{c} ({len(ws)}): {', '.join(sorted(set(ws)))}\n")
        out.write("\nPOS tagged (word/tag):\n")
        out.write(" ".join(f"{w}/{t}" for w, t in tagged) + "\n")

        out.write("\n===== spaCy =====\n")
        out.write(f"Number of sentences: {len(list(doc.sents))}\n")
        out.write(f"Number of word tokens: {sum(1 for t in doc if not t.is_space)}\n")
        for c, ws in s_cats.items():
            out.write(f"{c} ({len(ws)}): {', '.join(sorted(set(ws)))}\n")
        out.write("\nToken | POS | Tag | Lemma\n")
        for t in doc:
            if not t.is_space:
                out.write(f"{t.text} | {t.pos_} | {t.tag_} | {t.lemma_}\n")

    print(f"NLTK: {len(sentences)} sentences, {len(tokens)} tokens")
    print(f"spaCy: {len(list(doc.sents))} sentences, {len(doc)} tokens")
    print("Counts (NLTK):", {k: len(v) for k, v in n_cats.items()})
    print(f"Full output written to {out_path}")


if __name__ == "__main__":
    main()