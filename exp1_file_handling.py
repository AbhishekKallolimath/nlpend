"""Experiment 1: File Handling Using Python
Read a file -> load into RAM -> count words/lines/sentences -> write to output.txt
"""
import os
import re


def read_file(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def count_stats(text):
    lines = text.splitlines()
    non_empty_lines = [l for l in lines if l.strip()]
    words = re.findall(r"[A-Za-z0-9]+(?:['’\-][A-Za-z0-9]+)*", text)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return {
        "Lines (total)": len(lines),
        "Lines (non-empty)": len(non_empty_lines),
        "Words": len(words),
        "Sentences": len(sentences),
        "Characters": len(text),
    }


def write_file(path, text, stats=None):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
        if stats:
            f.write("\n\n----- STATISTICS -----\n")
            for k, v in stats.items():
                f.write(f"{k}: {v}\n")


INPUT_FILE = "input.txt"
OUTPUT_FILE = "output.txt"


def main():
    if not os.path.isfile(INPUT_FILE):
        print(f"Error: '{INPUT_FILE}' not found in the current folder.")
        return
    text = read_file(INPUT_FILE)
    if not text.strip():
        print("The input file is empty.")
        return
    stats = count_stats(text)
    for k, v in stats.items():
        print(f"{k}: {v}")
    write_file(OUTPUT_FILE, text, stats)
    print(f"\nData and statistics written to '{OUTPUT_FILE}'")


if __name__ == "__main__":
    main()