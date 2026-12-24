"""Experiment 4 (Additional Task): IMDB Movie Review Sentiment Classification via LLM API.

Evaluates `DeepSeek-V4.1-Flash` on a stratified 120-review test subset from the official
`stanfordnlp/imdb` test split (60 positive, 60 negative; 40 short / 40 medium / 40 long)
across three Prompt Engineering strategies:
  1. Zero-shot Prompting
  2. Few-shot Prompting (4 balanced exemplars drawn strictly from the official train split)
  3. Structured Output + Role & Sentiment Rubric (JSON output with confidence & sarcasm flag)

Computes Accuracy, Macro-F1, Precision/Recall, Confusion Matrices, Length-Bucketed Accuracy,
JSON Format Compliance Rate, Latency & Token Cost, Confidence Calibration, and Error Analysis.
"""
from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from api_client import TongjiOpenAIClient, save_json  # noqa: E402

DATA_PATH = ROOT / "data" / "imdb_test_120.json"
OUT_PATH = ROOT / "outputs" / "exp4_imdb_results.json"
CACHE_PATH = ROOT / "outputs" / "exp4_imdb_cache.json"

MAX_WORKERS = 2


def truncate_review(text: str, max_chars: int = 2400) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + " ...[truncated]"


def build_messages(strategy: str, review_text: str, few_shot_examples: list[dict[str, Any]]) -> list[dict[str, str]]:
    trimmed = truncate_review(review_text)
    if strategy == "zero_shot":
        return [
            {
                "role": "system",
                "content": "You are a sentiment classifier for IMDB movie reviews. Output ONLY one word: positive or negative.",
            },
            {
                "role": "user",
                "content": f"Classify the overall sentiment of the following movie review as either 'positive' or 'negative'.\n\nReview:\n{trimmed}\n\nSentiment:",
            },
        ]

    if strategy == "few_shot":
        examples_block = []
        for idx, ex in enumerate(few_shot_examples, start=1):
            examples_block.append(
                f"Example {idx}:\nReview: {ex['text']}\nSentiment: {ex['label_name']}"
            )
        joined = "\n\n".join(examples_block)
        return [
            {
                "role": "system",
                "content": "You are an accurate IMDB movie review sentiment classifier. Follow the examples and output ONLY 'positive' or 'negative'.",
            },
            {
                "role": "user",
                "content": (
                    f"{joined}\n\n"
                    f"Now classify the target review. Output ONLY 'positive' or 'negative'.\n"
                    f"Review: {trimmed}\nSentiment:"
                ),
            },
        ]

    if strategy == "structured_rubric":
        return [
            {
                "role": "system",
                "content": (
                    "You are a senior film critic and NLP sentiment annotator. "
                    "Determine the reviewer's OVERALL sentiment toward the movie carefully:\n"
                    "1. Distinguish plot summary from the reviewer's actual evaluation.\n"
                    "2. Watch closely for sarcasm, irony, or 'started strong but fell apart' reversals (weight the final verdict higher).\n"
                    "3. You MUST respond with a single valid JSON object and nothing else, matching this exact schema:\n"
                    '{"sentiment": "positive" | "negative", "confidence": <float 0.50-1.00>, "mixed_or_sarcastic": <bool>, "evidence": "<short phrase <=15 words>"}'
                ),
            },
            {
                "role": "user",
                "content": f"Analyze and classify this IMDB movie review:\n\n{trimmed}",
            },
        ]
    raise ValueError(f"Unknown strategy: {strategy}")


def parse_prediction(strategy: str, raw_content: str) -> dict[str, Any]:
    text = raw_content.strip()
    if strategy == "structured_rubric":
        json_strict_valid = False
        parsed: dict[str, Any] | None = None
        # Check strict JSON first
        try:
            parsed = json.loads(text)
            json_strict_valid = isinstance(parsed, dict)
        except json.JSONDecodeError:
            m = re.search(r"\{[\s\S]*\}", text)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                except json.JSONDecodeError:
                    parsed = None

        if isinstance(parsed, dict) and str(parsed.get("sentiment", "")).lower() in {"positive", "negative"}:
            sent = str(parsed["sentiment"]).lower()
            conf = parsed.get("confidence", 0.85)
            try:
                conf_f = max(0.5, min(1.0, float(conf)))
            except (TypeError, ValueError):
                conf_f = 0.85
            return {
                "pred_label": 1 if sent == "positive" else 0,
                "pred_name": sent,
                "json_valid": json_strict_valid,
                "json_parsed": True,
                "confidence": round(conf_f, 3),
                "mixed_or_sarcastic": bool(parsed.get("mixed_or_sarcastic", False)),
                "evidence": str(parsed.get("evidence", ""))[:160],
            }

    # Fallback / text label extraction
    low = text.lower()
    pos_hits = len(re.findall(r"\bpositive\b", low))
    neg_hits = len(re.findall(r"\bnegative\b", low))
    if pos_hits > neg_hits:
        pred_name = "positive"
    elif neg_hits > pos_hits:
        pred_name = "negative"
    elif "positive" in low:
        pred_name = "positive"
    elif "negative" in low:
        pred_name = "negative"
    else:
        pred_name = "negative"  # deterministic fallback

    return {
        "pred_label": 1 if pred_name == "positive" else 0,
        "pred_name": pred_name,
        "json_valid": False,
        "json_parsed": False,
        "confidence": None,
        "mixed_or_sarcastic": False,
        "evidence": "",
    }


def classify_one(
    client: TongjiOpenAIClient,
    strategy: str,
    sample: dict[str, Any],
    few_shot_examples: list[dict[str, Any]],
) -> dict[str, Any]:
    messages = build_messages(strategy, sample["text"], few_shot_examples)
    max_tok = 2048 if strategy == "structured_rubric" else 1536
    res = client.chat(messages, temperature=0.0, max_tokens=max_tok)
    raw_text = res.content or res.reasoning
    parsed = parse_prediction(strategy, raw_text)
    return {
        "sample_id": sample["sample_id"],
        "orig_index": sample["orig_index"],
        "true_label": sample["label"],
        "true_name": sample["label_name"],
        "word_count": sample["word_count"],
        "length_bucket": sample["length_bucket"],
        "pred_label": parsed["pred_label"],
        "pred_name": parsed["pred_name"],
        "correct": parsed["pred_label"] == sample["label"],
        "confidence": parsed["confidence"],
        "mixed_or_sarcastic": parsed["mixed_or_sarcastic"],
        "evidence": parsed["evidence"],
        "json_valid": parsed["json_valid"],
        "json_parsed": parsed["json_parsed"],
        "raw_output": res.content,
        "latency_s": res.latency_s,
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "total_tokens": res.total_tokens,
    }


def compute_strategy_metrics(strategy: str, preds: list[dict[str, Any]]) -> dict[str, Any]:
    y_true = [p["true_label"] for p in preds]
    y_pred = [p["pred_label"] for p in preds]
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    by_bucket: dict[str, dict[str, Any]] = {}
    for b in ("short", "medium", "long"):
        sub = [p for p in preds if p["length_bucket"] == b]
        b_acc = sum(1 for p in sub if p["correct"]) / max(1, len(sub))
        by_bucket[b] = {
            "count": len(sub),
            "correct": sum(1 for p in sub if p["correct"]),
            "accuracy": round(b_acc, 4),
        }

    latencies = [p["latency_s"] for p in preds]
    metrics: dict[str, Any] = {
        "strategy": strategy,
        "n_samples": len(preds),
        "correct_count": sum(1 for p in preds if p["correct"]),
        "error_count": sum(1 for p in preds if not p["correct"]),
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "per_class": {
            "negative": {"precision": round(float(prec[0]), 4), "recall": round(float(rec[0]), 4), "f1": round(float(f1[0]), 4)},
            "positive": {"precision": round(float(prec[1]), 4), "recall": round(float(rec[1]), 4), "f1": round(float(f1[1]), 4)},
        },
        "confusion_matrix": cm,  # [[TN, FP], [FN, TP]]
        "length_buckets": by_bucket,
        "avg_latency_s": round(float(np.mean(latencies)), 3),
        "median_latency_s": round(float(np.median(latencies)), 3),
        "avg_prompt_tokens": round(float(np.mean([p["prompt_tokens"] for p in preds])), 1),
        "avg_completion_tokens": round(float(np.mean([p["completion_tokens"] for p in preds])), 1),
        "avg_total_tokens": round(float(np.mean([p["total_tokens"] for p in preds])), 1),
        "total_tokens_sum": int(sum(p["total_tokens"] for p in preds)),
    }

    if strategy == "structured_rubric":
        metrics["json_strict_valid_rate"] = round(sum(1 for p in preds if p["json_valid"]) / len(preds), 4)
        metrics["json_parsed_rate"] = round(sum(1 for p in preds if p["json_parsed"]) / len(preds), 4)
        corr_confs = [p["confidence"] for p in preds if p["correct"] and p["confidence"] is not None]
        err_confs = [p["confidence"] for p in preds if not p["correct"] and p["confidence"] is not None]
        metrics["mean_confidence_correct"] = round(float(np.mean(corr_confs)), 4) if corr_confs else None
        metrics["mean_confidence_error"] = round(float(np.mean(err_confs)), 4) if err_confs else None
        mixed_sub = [p for p in preds if p["mixed_or_sarcastic"]]
        clean_sub = [p for p in preds if not p["mixed_or_sarcastic"]]
        metrics["mixed_or_sarcastic_count"] = len(mixed_sub)
        metrics["mixed_or_sarcastic_acc"] = round(sum(1 for p in mixed_sub if p["correct"]) / max(1, len(mixed_sub)), 4)
        metrics["non_mixed_acc"] = round(sum(1 for p in clean_sub if p["correct"]) / max(1, len(clean_sub)), 4)

    return metrics


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing dataset file {DATA_PATH}. Run src/prepare_imdb.py first.")
    dataset = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    samples: list[dict[str, Any]] = dataset["samples"]
    few_shot_examples: list[dict[str, Any]] = dataset["few_shot_train_examples"]

    cache: dict[str, dict[str, dict[str, Any]]] = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    client = TongjiOpenAIClient()
    strategies = ["zero_shot", "few_shot", "structured_rubric"]
    strategy_titles = {
        "zero_shot": "Zero-shot 零样本基础提示",
        "few_shot": "Few-shot 4-shot 少样本引导",
        "structured_rubric": "Structured Rubric 角色+规则+JSON结构化输出",
    }

    print(f"Running IMDB classification benchmark (n={len(samples)}) on model={client.model}...")
    all_summaries: dict[str, Any] = {}
    all_predictions: dict[str, list[dict[str, Any]]] = {}

    for strat in strategies:
        cache.setdefault(strat, {})
        todo = [s for s in samples if str(s["sample_id"]) not in cache[strat]]
        print(f"  -> Strategy [{strat}]: {len(samples) - len(todo)} cached, {len(todo)} to call (workers={MAX_WORKERS})")

        if todo:
            done_cnt = 0
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                futs = {
                    pool.submit(classify_one, client, strat, s, few_shot_examples): s
                    for s in todo
                }
                for fut in as_completed(futs):
                    rec = fut.result()
                    cache[strat][str(rec["sample_id"])] = rec
                    done_cnt += 1
                    if done_cnt % 20 == 0 or done_cnt == len(todo):
                        save_json(CACHE_PATH, cache)
                        print(f"     [{strat}] progress: {done_cnt}/{len(todo)}")

        ordered_preds = [cache[strat][str(s["sample_id"])] for s in samples]
        all_predictions[strat] = ordered_preds
        summary = compute_strategy_metrics(strat, ordered_preds)
        summary["title"] = strategy_titles[strat]
        all_summaries[strat] = summary
        print(
            f"     DONE [{strat}]: Acc={summary['accuracy']*100:.2f}% | Macro-F1={summary['macro_f1']*100:.2f}% | "
            f"Errors={summary['error_count']} | AvgLatency={summary['avg_latency_s']:.2f}s | AvgTokens={summary['avg_total_tokens']}"
        )

    # Collect interesting error cases & strategy disagreement cases
    sample_by_id = {s["sample_id"]: s for s in samples}
    error_cases = []
    for s in samples:
        sid = s["sample_id"]
        p_z = cache["zero_shot"][str(sid)]
        p_f = cache["few_shot"][str(sid)]
        p_s = cache["structured_rubric"][str(sid)]
        if not (p_z["correct"] and p_f["correct"] and p_s["correct"]):
            error_cases.append({
                "sample_id": sid,
                "orig_index": s["orig_index"],
                "true_name": s["label_name"],
                "word_count": s["word_count"],
                "length_bucket": s["length_bucket"],
                "snippet": s["text"][:320],
                "zero_shot_pred": p_z["pred_name"],
                "few_shot_pred": p_f["pred_name"],
                "structured_pred": p_s["pred_name"],
                "structured_conf": p_s["confidence"],
                "mixed_or_sarcastic": p_s["mixed_or_sarcastic"],
                "evidence": p_s["evidence"],
            })

    payload = {
        "task": "附加任务：基于 API 的 IMDB 影评情感分类基准实验",
        "dataset": dataset["dataset"],
        "seed": dataset["seed"],
        "sample_size": len(samples),
        "model": client.model,
        "temperature": 0.0,
        "stratification": dataset["stratification"],
        "summaries": all_summaries,
        "error_and_disagreement_cases": error_cases,
        "predictions": all_predictions,
    }
    save_json(OUT_PATH, payload)
    print(f"Saved Experiment 4 IMDB results to {OUT_PATH}")


if __name__ == "__main__":
    main()
