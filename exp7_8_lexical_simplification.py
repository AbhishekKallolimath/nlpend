"""Experiments 7 & 8: Lexical Simplification with BERT-base-uncased
Pipeline: mask complex word -> BERT generates top-1000 candidates ->
GloVe similarity >= 0.4 -> filters (same POS, different lemma, simpler/more frequent)
-> rank -> replace.

Reads input.txt, writes output.txt. Each line of input.txt:  <sentence><TAB><complex word>
Run: python exp7_8_lexical_simplification.py
"""
import re
import sys

import gensim.downloader as api
import spacy
from transformers import pipeline

TOP_K = 1000
SIM_THRESHOLD = 0.4


def load_spacy(name="en_core_web_sm"):
    try:
        return spacy.load(name)
    except OSError:
        from spacy.cli import download
        download(name)
        return spacy.load(name)


class LexicalSimplifier:
    def __init__(self):
        print("Loading BERT, spaCy and GloVe (first run downloads models)...")
        self.fill = pipeline("fill-mask", model="bert-base-uncased", top_k=TOP_K)
        self.mask = self.fill.tokenizer.mask_token          # "[MASK]"
        self.nlp = load_spacy()
        self.wv = api.load("glove-wiki-gigaword-100")
        # GloVe vocabulary is ordered by frequency -> index = frequency rank (lower = simpler)
        self.rank = self.wv.key_to_index

    def _pos_at(self, text, start):
        for tok in self.nlp(text):
            if tok.idx <= start < tok.idx + len(tok.text):
                return tok.pos_
        return None

    def _lemma(self, word):
        return self.nlp(word)[0].lemma_.lower()

    def simplify(self, sentence, target):
        m = re.search(r"\b" + re.escape(target) + r"\b", sentence, flags=re.I)
        if not m:
            return sentence, []
        start, end = m.span()
        t = target.lower()
        if t not in self.rank:
            return sentence, []

        masked = sentence[:start] + self.mask + sentence[end:]
        # BERT-LS trick: give BERT the original sentence too, so the candidates
        # keep the meaning of the complex word
        raw = self.fill(f"{sentence} [SEP] {masked}")
        orig_pos = self._pos_at(sentence, start)
        t_lemma = self._lemma(t)

        cands, seen = [], set()
        for bert_rank, c in enumerate(raw):
            w = c["token_str"].strip().lower()
            if (not w.isalpha()) or w == t or w in seen or w not in self.rank:
                continue
            seen.add(w)
            sim = float(self.wv.similarity(t, w))
            if sim < SIM_THRESHOLD:                                  # step 7
                continue
            if self._lemma(w) == t_lemma:                            # same word, other form
                continue
            if self.rank[w] > self.rank[t]:                          # candidate is rarer -> not simpler
                continue
            new_sent = sentence[:start] + w + sentence[end:]
            if orig_pos and self._pos_at(new_sent, start) != orig_pos:  # POS filter
                continue
            cands.append({"word": w, "sim": sim, "bert": bert_rank, "freq": self.rank[w]})

        if not cands:
            return sentence, []

        # combine three rankings: BERT rank, similarity, frequency (simplicity)
        for key, rev in (("bert", False), ("sim", True), ("freq", False)):
            for r, c in enumerate(sorted(cands, key=lambda x: x[key], reverse=rev)):
                c["score"] = c.get("score", 0) + r
        cands.sort(key=lambda x: x["score"])
        best = cands[0]["word"]
        if target[0].isupper():
            best = best.capitalize()
        return sentence[:start] + best + sentence[end:], cands[:5]


INPUT_FILE = "input.txt"
OUTPUT_FILE = "output.txt"


def main():
    simp = LexicalSimplifier()
    n = 0
    with open(INPUT_FILE, encoding="utf-8") as f, \
            open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        for line in f:
            line = line.rstrip("\n")
            if "\t" not in line:
                continue
            sentence, target = line.split("\t", 1)
            result, top = simp.simplify(sentence.strip(), target.strip())
            out.write(result + "\n")
            n += 1
            print(f"{target.strip()} -> {[c['word'] for c in top[:3]]}")
    print(f"Processed {n} lines -> {OUTPUT_FILE}")


if __name__ == "__main__":
    main()