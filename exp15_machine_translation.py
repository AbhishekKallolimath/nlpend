"""Experiment 15: Machine Translation with MarianMT (Hugging Face)
Translates every line of input.txt from SOURCE to TARGET, then back-translates
(round trip) and scores it with BLEU. Writes output.txt.

Run: python exp15_machine_translation.py [src] [tgt]      e.g.  en fr   (default en fr)
Model name used: Helsinki-NLP/opus-mt-<src>-<tgt>   (the pair must exist on the Hub,
e.g. en-fr/fr-en, en-de/de-en, en-es/es-en, en-hi/hi-en)
"""
import sys

import nltk
import torch
from nltk import word_tokenize
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu, sentence_bleu
from transformers import MarianMTModel, MarianTokenizer

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

INPUT_FILE = "input.txt"
OUTPUT_FILE = "output.txt"
_cache = {}
_smooth = SmoothingFunction().method1


def load_model(src, tgt):
    name = f"Helsinki-NLP/opus-mt-{src}-{tgt}"
    if name not in _cache:
        print(f"Loading {name} ...")
        _cache[name] = (MarianTokenizer.from_pretrained(name),
                        MarianMTModel.from_pretrained(name).eval())
    return _cache[name]


def translateSentences(sentences, source, target, batch_size=16):
    tok, model = load_model(source, target)
    results = []
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i:i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            gen = model.generate(**enc, num_beams=4, max_length=512)
        results.extend(tok.batch_decode(gen, skip_special_tokens=True))
    return results


def translateSentence(sentence, source, target):
    return translateSentences([sentence], source, target)[0]


def _toks(s):
    return word_tokenize(s.lower())


def getBLEU(original, round_trip):
    return sentence_bleu([_toks(original)], _toks(round_trip), smoothing_function=_smooth)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "en"
    tgt = sys.argv[2] if len(sys.argv) > 2 else "fr"
    with open(INPUT_FILE, encoding="utf-8", errors="replace") as f:
        sentences = [l.strip() for l in f if l.strip()]
    if not sentences:
        print("input.txt is empty.")
        return

    translations = translateSentences(sentences, src, tgt)
    round_trips = translateSentences(translations, tgt, src)

    lines = [f"Translation {src} -> {tgt}, round trip back to {src}\n"]
    for o, t, r in zip(sentences, translations, round_trips):
        lines += [f"Original   : {o}", f"Translation: {t}",
                  f"Round trip : {r}", f"Sentence BLEU: {getBLEU(o, r):.4f}", ""]
    corpus = corpus_bleu([[_toks(o)] for o in sentences],
                         [_toks(r) for r in round_trips], smoothing_function=_smooth)
    lines.append(f"Corpus BLEU (original vs round trip): {corpus:.4f}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWritten to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
