"""Experiments 12 & 13: Hidden Markov Model + Viterbi
Part A: coloured-ball (urn) problem  -> checks the Viterbi implementation.
Part B: POS tagger trained on the Brown corpus (universal tagset), tested on
        held-out Brown sentences and on the sentences in input.txt.
Reads input.txt, writes output.txt.   Run: python exp12_13_hmm.py
"""
import math
from collections import Counter, defaultdict

INPUT_FILE = "input.txt"
OUTPUT_FILE = "output.txt"
NEG = -1e18


def lg(p):
    return math.log(p) if p > 0 else NEG


def viterbi(obs, states, start_p, trans_p, emit_p):
    """start_p[s], trans_p[prev][s] : probabilities; emit_p(s, o) -> probability.
    Returns (best_path, probability of best path)."""
    V = [{s: lg(start_p[s]) + lg(emit_p(s, obs[0])) for s in states}]
    back = [{}]
    for t in range(1, len(obs)):
        V.append({})
        back.append({})
        for s in states:
            e = lg(emit_p(s, obs[t]))
            best_prev = max(states, key=lambda p: V[t - 1][p] + lg(trans_p[p][s]))
            V[t][s] = V[t - 1][best_prev] + lg(trans_p[best_prev][s]) + e
            back[t][s] = best_prev
    last = max(states, key=lambda s: V[-1][s])
    path = [last]
    for t in range(len(obs) - 1, 0, -1):
        path.insert(0, back[t][path[0]])
    return path, math.exp(V[-1][last]) if V[-1][last] > -700 else 0.0


# ---------------- Part A : coloured ball problem ----------------
# NOTE: classic 3-urn example. If your class used different tables, edit them here.
def ball_problem():
    states = ["Urn1", "Urn2", "Urn3"]
    start = {"Urn1": 0.2, "Urn2": 0.4, "Urn3": 0.4}
    trans = {"Urn1": {"Urn1": 0.5, "Urn2": 0.2, "Urn3": 0.3},
             "Urn2": {"Urn1": 0.3, "Urn2": 0.5, "Urn3": 0.2},
             "Urn3": {"Urn1": 0.2, "Urn2": 0.3, "Urn3": 0.5}}
    emit = {"Urn1": {"Red": 0.5, "White": 0.5},
            "Urn2": {"Red": 0.4, "White": 0.6},
            "Urn3": {"Red": 0.7, "White": 0.3}}
    obs = ["Red", "White", "Red"]
    path, p = viterbi(obs, states, start, trans, lambda s, o: emit[s][o])
    return obs, path, p


# ---------------- Part B : POS tagger ----------------
class HMMTagger:
    def __init__(self):
        self.tags = []

    def train(self, tagged_sents):
        init, trans = Counter(), defaultdict(Counter)
        emit, tag_count, word_count = defaultdict(Counter), Counter(), Counter()
        for sent in tagged_sents:
            prev = None
            for w, t in sent:
                w = w.lower()
                tag_count[t] += 1
                emit[t][w] += 1
                word_count[w] += 1
                if prev is None:
                    init[t] += 1
                else:
                    trans[prev][t] += 1
                prev = t
        self.tags = sorted(tag_count)
        n_sent, T = len(tagged_sents), len(self.tags)
        self.start = {t: (init[t] + 1) / (n_sent + T) for t in self.tags}            # add-1 smoothing
        self.trans = {p: {t: (trans[p][t] + 1) / (sum(trans[p].values()) + T)
                          for t in self.tags} for p in self.tags}
        self.emit_c, self.tag_count, self.word_count = emit, tag_count, word_count
        # unknown words: use the tag distribution of words seen only once (hapax)
        hapax = Counter()
        for t in self.tags:
            hapax[t] = sum(1 for w, c in emit[t].items() if word_count[w] == 1)
        h_total = sum(hapax.values())
        total = sum(tag_count.values())
        self.oov = {t: ((hapax[t] + 0.01) / (h_total + 0.01 * T)) / (tag_count[t] / total)
                    for t in self.tags}

    def emission(self, tag, word):
        if word in self.word_count:
            return self.emit_c[tag][word] / self.tag_count[tag]
        return self.oov[tag] * 1e-6

    def tag(self, words):
        if not words:
            return []
        lw = [w.lower() for w in words]
        path, _ = viterbi(lw, self.tags, self.start, self.trans, self.emission)
        return list(zip(words, path))


def main():
    import nltk
    for pkg in ["brown", "universal_tagset", "punkt", "punkt_tab"]:
        nltk.download(pkg, quiet=True)
    from nltk.corpus import brown
    from nltk import word_tokenize

    out = []
    out.append("===== PART A: Coloured ball (urn) problem =====")
    obs, path, p = ball_problem()
    out.append("Observations : " + " -> ".join(obs))
    out.append("Best state path: " + " -> ".join(path) + f"   (probability {p:.6f})")
    out.append("Expected for this example: Urn3 -> Urn3 -> Urn3\n")

    out.append("===== PART B: POS tagger on Brown corpus (universal tagset) =====")
    sents = [[(w, t) for w, t in s] for s in brown.tagged_sents(tagset="universal")]
    cut = int(len(sents) * 0.9)
    train, test = sents[:cut], sents[cut:]
    tagger = HMMTagger()
    tagger.train(train)
    correct = total = 0
    for s in test:
        pred = tagger.tag([w for w, _ in s])
        for (_, g), (_, p_) in zip(s, pred):
            correct += g == p_
            total += 1
    out.append(f"Trained on {len(train)} sentences, tested on {len(test)} unseen sentences")
    out.append(f"Tagging accuracy: {correct / total:.2%}\n")

    out.append("===== TAGGED input.txt =====")
    with open(INPUT_FILE, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(" ".join(f"{w}/{t}" for w, t in tagger.tag(word_tokenize(line))))

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"\nWritten to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
