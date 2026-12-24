"""Download and create a stratified, reproducible IMDB test subset (seed=42).

Downloads the official `stanfordnlp/imdb` parquet files (direct from HF mirror with
automatic fallback to HuggingFace Hub / Stanford archive), strips HTML tags, and
samples 120 balanced test reviews (60 negative, 60 positive) stratified across
3 word-length buckets:
- short:  < 150 words   (20 neg + 20 pos)
- medium: 150-299 words (20 neg + 20 pos)
- long:   >= 300 words  (20 neg + 20 pos)

Also extracts 4 balanced few-shot exemplars strictly from the official train split
to guarantee zero leakage into the evaluation set.
"""
from __future__ import annotations

import html
import json
import random
import re
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / ".cache" / "imdb"
OUT_PATH = ROOT / "data" / "imdb_test_120.json"

PARQUET_URLS = {
    "test": [
        "https://hf-mirror.com/datasets/stanfordnlp/imdb/resolve/main/plain_text/test-00000-of-00001.parquet",
        "https://huggingface.co/datasets/stanfordnlp/imdb/resolve/main/plain_text/test-00000-of-00001.parquet",
    ],
    "train": [
        "https://hf-mirror.com/datasets/stanfordnlp/imdb/resolve/main/plain_text/train-00000-of-00001.parquet",
        "https://huggingface.co/datasets/stanfordnlp/imdb/resolve/main/plain_text/train-00000-of-00001.parquet",
    ],
}


def download_parquet(split: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = CACHE_DIR / f"{split}.parquet"
    if target.exists() and target.stat().st_size > 1_000_000:
        print(f"Using cached {target}")
        return target

    last_err: Exception | None = None
    for url in PARQUET_URLS[split]:
        for trust_env in (False, True):
            try:
                print(f"Downloading {split} parquet from {url} (trust_env={trust_env})...")
                s = requests.Session()
                s.trust_env = trust_env
                r = s.get(url, timeout=60, stream=True)
                r.raise_for_status()
                with target.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 16):
                        if chunk:
                            f.write(chunk)
                print(f"Downloaded {target} ({target.stat().st_size / 1e6:.2f} MB)")
                return target
            except Exception as exc:
                last_err = exc
                if target.exists():
                    target.unlink()
    raise RuntimeError(f"Failed to download {split} parquet: {last_err}")


def clean_review(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def length_bucket(word_count: int) -> str:
    if word_count < 150:
        return "short"
    if word_count < 300:
        return "medium"
    return "long"


def main() -> None:
    rng = random.Random(42)
    test_pq = download_parquet("test")
    train_pq = download_parquet("train")

    df_test = pd.read_parquet(test_pq)
    df_train = pd.read_parquet(train_pq)
    print(f"Loaded official IMDB splits: train={len(df_train)}, test={len(df_test)}")

    buckets: dict[tuple[int, str], list[dict]] = {
        (lbl, b): [] for lbl in (0, 1) for b in ("short", "medium", "long")
    }
    for idx, row in df_test.iterrows():
        cleaned = clean_review(str(row["text"]))
        wc = len(cleaned.split())
        if wc < 25 or wc > 800:
            continue
        lbl = int(row["label"])
        b = length_bucket(wc)
        buckets[(lbl, b)].append({
            "orig_index": int(idx),
            "label": lbl,
            "label_name": "positive" if lbl == 1 else "negative",
            "word_count": wc,
            "char_count": len(cleaned),
            "length_bucket": b,
            "text": cleaned,
        })

    selected: list[dict] = []
    for lbl in (0, 1):
        for b in ("short", "medium", "long"):
            pool = buckets[(lbl, b)]
            rng.shuffle(pool)
            selected.extend(pool[:20])

    rng.shuffle(selected)
    for sample_id, item in enumerate(selected, start=1):
        item["sample_id"] = sample_id

    # Extract 4 clean, concise, balanced exemplars from TRAIN split (zero test leakage)
    train_pos = []
    train_neg = []
    for idx, row in df_train.iterrows():
        cleaned = clean_review(str(row["text"]))
        wc = len(cleaned.split())
        if 45 <= wc <= 110:
            lbl = int(row["label"])
            rec = {
                "orig_train_index": int(idx),
                "label": lbl,
                "label_name": "positive" if lbl == 1 else "negative",
                "word_count": wc,
                "text": cleaned,
            }
            if lbl == 1:
                train_pos.append(rec)
            else:
                train_neg.append(rec)
    rng.shuffle(train_pos)
    rng.shuffle(train_neg)
    few_shot_examples = [train_pos[0], train_neg[0], train_pos[1], train_neg[1]]

    payload = {
        "dataset": "stanfordnlp/imdb",
        "seed": 42,
        "test_total_in_official_split": int(len(df_test)),
        "sample_size": len(selected),
        "stratification": {
            "labels": {"negative": 60, "positive": 60},
            "length_buckets": {"short (<150w)": 40, "medium (150-299w)": 40, "long (>=300w)": 40},
        },
        "few_shot_train_examples": few_shot_examples,
        "samples": selected,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(selected)} stratified IMDB test reviews and 4 train exemplars to {OUT_PATH}")


if __name__ == "__main__":
    main()
