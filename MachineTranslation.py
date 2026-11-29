import torch
from transformers import MarianMTModel, MarianTokenizer

ROLL_NUMBER = "20241COM0001"      # e.g. 20241COM1661
INPUT_FILE = "input.txt"
OUTPUT_FILE = f"{ROLL_NUMBER}.txt"

EN_DE = "Helsinki-NLP/opus-mt-en-de"
DE_EN = "Helsinki-NLP/opus-mt-de-en"


def load(name):
    tok = MarianTokenizer.from_pretrained(name)
    model = MarianMTModel.from_pretrained(name).eval()
    return tok, model


def translate_line(text, tok, model):
    if not text.strip():              # keep blank lines blank
        return ""
    inputs = tok(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        out = model.generate(**inputs)   # default settings = reference behaviour
    return tok.decode(out[0], skip_special_tokens=True)


def main():
    with open(INPUT_FILE, encoding="utf-8") as f:
        lines = [l.strip() for l in f.read().splitlines()]

    en_de_tok, en_de_model = load(EN_DE)
    de_en_tok, de_en_model = load(DE_EN)

    german = [translate_line(l, en_de_tok, en_de_model) for l in lines]        # (a) en -> de
    back = [translate_line(g, de_en_tok, de_en_model) for g in german]         # (b) de -> en

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(back) + "\n")

    for e, g, b in zip(lines, german, back):
        print(f"EN : {e}\nDE : {g}\nRT : {b}\n")
    print(f"Saved -> {OUTPUT_FILE}")


if __name__ == "__main__":
    main()