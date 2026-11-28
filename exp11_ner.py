"""Experiment 11: Named Entity Recognition - NLTK vs spaCy
Reads input.txt, writes output.txt (entities, counts per type, speed, agreement).
Run: python exp11_ner.py
"""
import time
from collections import Counter

import nltk
import spacy
from nltk import ne_chunk, pos_tag, sent_tokenize, word_tokenize

for pkg in ["punkt", "punkt_tab", "averaged_perceptron_tagger",
            "averaged_perceptron_tagger_eng", "maxent_ne_chunker",
            "maxent_ne_chunker_tab", "words"]:
    nltk.download(pkg, quiet=True)

INPUT_FILE = "input.txt"
OUTPUT_FILE = "output.txt"

# map both tools' labels onto 3 common types so they can be compared
COMMON = {"PERSON": "PERSON", "ORGANIZATION": "ORGANIZATION", "ORG": "ORGANIZATION",
          "GPE": "LOCATION", "LOC": "LOCATION", "LOCATION": "LOCATION", "GSP": "LOCATION"}


def load_spacy(name="en_core_web_sm"):
    try:
        return spacy.load(name)
    except OSError:
        from spacy.cli import download
        download(name)
        return spacy.load(name)


def nltk_ner(text):
    ents = []
    for sent in sent_tokenize(text):
        tree = ne_chunk(pos_tag(word_tokenize(sent)))
        for st in tree:
            if hasattr(st, "label"):
                ents.append((" ".join(w for w, _ in st.leaves()), st.label()))
    return ents


def spacy_ner(nlp, text):
    return [(e.text, e.label_) for e in nlp(text).ents]


def timed(fn, *args, repeats=3):
    best, result = float("inf"), None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn(*args)
        best = min(best, time.perf_counter() - t0)
    return result, best


def common_set(ents):
    return {(t.lower(), COMMON[l]) for t, l in ents if l in COMMON}


def main():
    with open(INPUT_FILE, encoding="utf-8", errors="replace") as f:
        text = f.read()
    nlp = load_spacy()
    nlp(text[:100])                                # warm-up so timing is fair

    n_ents, n_time = timed(nltk_ner, text)
    s_ents, s_time = timed(spacy_ner, nlp, text)
    n_set, s_set = common_set(n_ents), common_set(s_ents)
    union = n_set | s_set
    agree = len(n_set & s_set) / len(union) if union else 1.0

    lines = []
    for name, ents, secs in (("NLTK", n_ents, n_time), ("spaCy", s_ents, s_time)):
        lines.append(f"===== {name} =====")
        lines.append(f"Time: {secs:.4f} s    Entities found: {len(ents)}")
        lines.append("Counts by label: " + str(dict(Counter(l for _, l in ents))))
        c = Counter(COMMON[l] for _, l in ents if l in COMMON)
        lines.append(f"PERSON={c['PERSON']}  ORGANIZATION={c['ORGANIZATION']}  LOCATION={c['LOCATION']}")
        for t, l in ents:
            lines.append(f"   {t}  [{l}]")
        lines.append("")
    lines.append("===== COMPARISON =====")
    lines.append(f"Faster tool: {'spaCy' if s_time < n_time else 'NLTK'} "
                 f"(NLTK {n_time:.4f}s vs spaCy {s_time:.4f}s)")
    lines.append(f"Agreement on PERSON/ORG/LOCATION entities (Jaccard): {agree:.2%}")
    lines.append("Only NLTK found : " + str(sorted(n_set - s_set)))
    lines.append("Only spaCy found: " + str(sorted(s_set - n_set)))
    lines.append("Judge accuracy by checking the 'only' lists manually against the text "
                 "(spaCy's statistical model is normally the better tagger).")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWritten to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
