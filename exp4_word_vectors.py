"""Experiment 4: Word Vector Usage (gensim)
Reads input.txt, writes output.txt. One query per line:
  1 word   -> vector + most similar word          e.g.  king
  2 words  -> similarity                          e.g.  king queen
  3 words  -> analogy  w1 : w2 :: w3 : ?          e.g.  man king woman
  3 words + options (best option by cosine)       e.g.  man king woman | queen, prince, car
"""
import numpy as np
import gensim.downloader as api

MODEL_NAME = "glove-wiki-gigaword-100"   # ~130 MB. Alternative: "word2vec-google-news-300" (1.6 GB)
print(f"Loading '{MODEL_NAME}' (first run downloads it)...")
wv = api.load(MODEL_NAME)


def get_word_vector(word):
    word = word.lower()
    if word not in wv.key_to_index:
        raise KeyError(f"'{word}' is not in the vocabulary")
    return wv[word]


def most_similar_word(vector, exclude=()):
    exclude = {w.lower() for w in exclude}
    for w, score in wv.similar_by_vector(vector, topn=len(exclude) + 5):
        if w not in exclude:
            return w, float(score)


def word_similarity(w1, w2):
    get_word_vector(w1), get_word_vector(w2)      # raises if OOV
    return float(wv.similarity(w1.lower(), w2.lower()))


def analogy(w1, w2, w3):
    """w1 is to w2 as w3 is to ?  -> positive=[w2, w3], negative=[w1]"""
    for w in (w1, w2, w3):
        get_word_vector(w)
    res = wv.most_similar(positive=[w2.lower(), w3.lower()],
                          negative=[w1.lower()], topn=1)
    return res[0]


def getVectorSimilarity(v1, v2):
    """Cosine similarity of two vectors."""
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.dot(v1, v2) / denom) if denom else 0.0


def analogy_with_options(w1, w2, w3, options):
    X = get_word_vector(w3) + get_word_vector(w2) - get_word_vector(w1)
    bestOption, bestSimilarity = None, -2.0
    for opt in options:
        try:
            s = getVectorSimilarity(X, get_word_vector(opt))
        except KeyError:
            print(f"  (skipping out-of-vocabulary option '{opt}')")
            continue
        if s > bestSimilarity:
            bestSimilarity, bestOption = s, opt
    return bestOption, bestSimilarity


INPUT_FILE = "input.txt"
OUTPUT_FILE = "output.txt"


def process_line(line):
    options = []
    if "|" in line:
        line, opts = line.split("|", 1)
        options = [o.strip().lower() for o in opts.split(",") if o.strip()]
    ws = line.lower().split()
    out = []
    if len(ws) == 1:
        v = get_word_vector(ws[0])
        out.append(f"Word vector ({len(v)} dims): " + " ".join(f"{x:.4f}" for x in v))
        w, s = most_similar_word(v, exclude=[ws[0]])
        out.append(f"Most similar word: {w} ({s:.4f})")
    elif len(ws) == 2:
        out.append(f"Similarity({ws[0]}, {ws[1]}) = {word_similarity(*ws):.4f}")
    elif len(ws) == 3:
        w, s = analogy(*ws)
        out.append(f"Analogy: {ws[0]} : {ws[1]} :: {ws[2]} : {w}  (score {s:.4f})")
        if options:
            best, sc = analogy_with_options(*ws, options)
            out.append(f"Best option among {options}: {best} (cosine {sc:.4f})")
    else:
        out.append("Please give 1, 2 or 3 words per line.")
    return out


def main():
    with open(INPUT_FILE, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        for line in lines:
            out.write(f"INPUT: {line}\n")
            try:
                for r in process_line(line):
                    out.write(r + "\n")
            except KeyError as e:
                out.write(f"Error: {e}\n")
            out.write("\n")
    print(f"Processed {len(lines)} lines -> {OUTPUT_FILE}")


if __name__ == "__main__":
    main()