"""Experiment 4B: Classical Supervised ML Baselines + Cross-Model LLM (`Qwen4-35B-A3B`)
+ Selective Prediction Risk-Coverage Calibration + TF-IDF Semantic Space Analysis on IMDB.

Trains 3 classical supervised models (TF-IDF + MultinomialNB, LogisticRegression, LinearSVC)
on all 25,000 official IMDB training reviews and evaluates them on both the full 25,000 test
set and our exact 120 stratified test subset. Also runs `Qwen4-35B-A3B` (zero-shot) on the
same 120 reviews, computes 2D SVD semantic coordinates, top discriminative sentiment words,
selective prediction risk-coverage curves, and cascaded routing cost/accuracy simulations.
"""
from __future__ import annotations

import html
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from api_client import TongjiOpenAIClient, save_json  # noqa: E402
from exp4_imdb_classify import build_messages, compute_strategy_metrics, parse_prediction  # noqa: E402

IMDB_120_PATH = ROOT / "data" / "imdb_test_120.json"
EXP4_PATH = ROOT / "outputs" / "exp4_imdb_results.json"
TRAIN_PQ = ROOT / ".cache" / "imdb" / "train.parquet"
TEST_PQ = ROOT / ".cache" / "imdb" / "test.parquet"
QWEN_CACHE_PATH = ROOT / "outputs" / "exp4b_qwen_cache.json"
OUT_PATH = ROOT / "outputs" / "exp4b_imdb_extended.json"


def clean_text(s: str) -> str:
    s = html.unescape(str(s))
    s = re.sub(r"<br\s*/?>", " ", s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip()


def run_classical_ml(samples_120: list[dict[str, Any]]) -> dict[str, Any]:
    print("Training classical supervised ML baselines on 25,000 official IMDB train reviews...")
    df_tr = pd.read_parquet(TRAIN_PQ)
    df_te = pd.read_parquet(TEST_PQ)

    X_train_txt = [clean_text(t) for t in df_tr["text"]]
    y_train = df_tr["label"].astype(int).to_numpy()
    X_full_te_txt = [clean_text(t) for t in df_te["text"]]
    y_full_te = df_te["label"].astype(int).to_numpy()

    X_120_txt = [clean_text(s["text"]) for s in samples_120]
    y_120 = np.array([s["label"] for s in samples_120], dtype=int)

    vec = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), sublinear_tf=True, min_df=3)
    t0 = time.perf_counter()
    X_tr = vec.fit_transform(X_train_txt)
    X_full_te = vec.transform(X_full_te_txt)
    X_120 = vec.transform(X_120_txt)
    vec_time = time.perf_counter() - t0

    models = {
        "TF-IDF + MultinomialNB": MultinomialNB(alpha=0.5),
        "TF-IDF + LogisticRegression": LogisticRegression(C=2.0, max_iter=1000, random_state=42),
        "TF-IDF + LinearSVC": LinearSVC(C=0.5, random_state=42),
    }

    ml_results = {}
    lr_model = None
    for name, clf in models.items():
        ts = time.perf_counter()
        clf.fit(X_tr, y_train)
        fit_s = time.perf_counter() - ts
        if "LogisticRegression" in name:
            lr_model = clf

        pred_full = clf.predict(X_full_te)
        acc_full = float(accuracy_score(y_full_te, pred_full))

        ti = time.perf_counter()
        pred_120 = clf.predict(X_120)
        inf_ms = (time.perf_counter() - ti) * 1000.0 / len(y_120)

        acc_120 = float(accuracy_score(y_120, pred_120))
        _, _, macro_f1, _ = precision_recall_fscore_support(y_120, pred_120, average="macro", zero_division=0)
        cm = confusion_matrix(y_120, pred_120, labels=[0, 1]).tolist()

        by_bucket = {}
        for b in ("short", "medium", "long"):
            idxs = [i for i, s in enumerate(samples_120) if s["length_bucket"] == b]
            b_acc = float(np.mean(pred_120[idxs] == y_120[idxs]))
            by_bucket[b] = round(b_acc, 4)

        print(f"  -> {name}: Full25k Acc={acc_full*100:.2f}% | Sub120 Acc={acc_120*100:.2f}% | Macro-F1={macro_f1*100:.2f}% | fit={fit_s:.2f}s")
        ml_results[name] = {
            "full_25k_accuracy": round(acc_full, 4),
            "sub_120_accuracy": round(acc_120, 4),
            "sub_120_macro_f1": round(float(macro_f1), 4),
            "sub_120_errors": int(np.sum(pred_120 != y_120)),
            "confusion_matrix_120": cm,
            "length_buckets": by_bucket,
            "fit_time_s": round(fit_s + vec_time, 2),
            "infer_ms_per_sample": round(inf_ms, 4),
            "preds_120": pred_120.tolist(),
        }

    # Top discriminative features from LogisticRegression
    assert lr_model is not None
    coefs = lr_model.coef_[0]
    feat_names = np.array(vec.get_feature_names_out())
    top_pos_idx = np.argsort(coefs)[-12:][::-1]
    top_neg_idx = np.argsort(coefs)[:12]
    top_features = {
        "positive": [{"term": str(feat_names[i]), "weight": round(float(coefs[i]), 3)} for i in top_pos_idx],
        "negative": [{"term": str(feat_names[i]), "weight": round(float(coefs[i]), 3)} for i in top_neg_idx],
    }

    # 2D TruncatedSVD semantic space + LR decision margin for the 120 samples
    svd = TruncatedSVD(n_components=2, random_state=42)
    coords_tr = svd.fit_transform(X_tr)
    coords_120 = svd.transform(X_120)
    lr_margins = lr_model.decision_function(X_120)
    semantic_points = []
    for i, s in enumerate(samples_120):
        semantic_points.append({
            "sample_id": s["sample_id"],
            "label": s["label"],
            "word_count": s["word_count"],
            "svd1": round(float(coords_120[i, 0]), 4),
            "svd2": round(float(coords_120[i, 1]), 4),
            "lr_margin": round(float(lr_margins[i]), 4),
        })

    return {
        "models": ml_results,
        "top_features": top_features,
        "svd_explained_var": [round(float(x), 4) for x in svd.explained_variance_ratio_],
        "semantic_points_120": semantic_points,
    }


def run_qwen_zero_shot(samples_120: list[dict[str, Any]]) -> dict[str, Any]:
    """Run Qwen4-35B-A3B Zero-shot on the exact same 120 IMDB reviews for cross-model comparison."""
    client = TongjiOpenAIClient(model="Qwen4-35B-A3B")
    cache: dict[str, dict[str, Any]] = {}
    if QWEN_CACHE_PATH.exists():
        cache = json.loads(QWEN_CACHE_PATH.read_text(encoding="utf-8"))

    todo = [s for s in samples_120 if str(s["sample_id"]) not in cache]
    print(f"Running cross-model IMDB Zero-shot on Qwen4-35B-A3B: {len(samples_120)-len(todo)} cached, {len(todo)} to call")

    def call_one(s: dict[str, Any]) -> dict[str, Any]:
        msgs = build_messages("zero_shot", s["text"], [])
        res = client.chat(msgs, temperature=0.0, max_tokens=1024)
        parsed = parse_prediction("zero_shot", res.content or res.reasoning)
        return {
            "sample_id": s["sample_id"],
            "orig_index": s["orig_index"],
            "true_label": s["label"],
            "true_name": s["label_name"],
            "word_count": s["word_count"],
            "length_bucket": s["length_bucket"],
            "pred_label": parsed["pred_label"],
            "pred_name": parsed["pred_name"],
            "correct": parsed["pred_label"] == s["label"],
            "latency_s": res.latency_s,
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "total_tokens": res.total_tokens,
        }

    if todo:
        done = 0
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = {pool.submit(call_one, s): s for s in todo}
            for fut in as_completed(futs):
                rec = fut.result()
                cache[str(rec["sample_id"])] = rec
                done += 1
                if done % 20 == 0 or done == len(todo):
                    save_json(QWEN_CACHE_PATH, cache)
                    print(f"  [Qwen4-35B-A3B] progress: {done}/{len(todo)}")

    ordered = [cache[str(s["sample_id"])] for s in samples_120]
    summary = compute_strategy_metrics("qwen4_zero_shot", ordered)
    print(f"  DONE [Qwen4-35B-A3B]: Acc={summary['accuracy']*100:.2f}% | Macro-F1={summary['macro_f1']*100:.2f}% | AvgLat={summary['avg_latency_s']}s | AvgTok={summary['avg_total_tokens']}")
    return {"summary": summary, "predictions": ordered}


def compute_calibration_and_cascade(exp4: dict[str, Any], ml_lr_preds: list[int], qwen_preds: list[dict[str, Any]]) -> dict[str, Any]:
    preds_s = exp4["predictions"]["structured_rubric"]
    preds_z = exp4["predictions"]["zero_shot"]
    preds_f = exp4["predictions"]["few_shot"]

    # 1. Risk-Coverage sweep on Structured Rubric verbalized confidence
    thresholds = [0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95, 0.97]
    rc_curve = []
    for tau in thresholds:
        auto = [p for p in preds_s if (p["confidence"] or 0.0) >= tau]
        cov = len(auto) / len(preds_s)
        acc = (sum(1 for p in auto if p["correct"]) / len(auto)) if auto else 1.0
        err_caught = sum(1 for p in preds_s if (not p["correct"]) and ((p["confidence"] or 0.0) < tau))
        rc_curve.append({
            "threshold": tau,
            "coverage": round(cov, 4),
            "human_review_rate": round(1.0 - cov, 4),
            "auto_count": len(auto),
            "auto_accuracy": round(acc, 4),
            "errors_caught_of_4": err_caught,
        })

    # 2. Cascaded Routing Simulation:
    # Route A: Zero-shot on short+medium (n=80), Few-shot on long (n=40)
    cas_a_correct = 0
    cas_a_tokens = 0
    cas_a_lat = 0.0
    for pz, pf in zip(preds_z, preds_f):
        if pz["length_bucket"] == "long":
            cas_a_correct += int(pf["correct"])
            cas_a_tokens += pf["total_tokens"]
            cas_a_lat += pf["latency_s"]
        else:
            cas_a_correct += int(pz["correct"])
            cas_a_tokens += pz["total_tokens"]
            cas_a_lat += pz["latency_s"]

    # Route B: Majority Vote Ensemble (DeepSeek Few-shot + DeepSeek Structured + Qwen4 Zero-shot)
    ens_correct = 0
    for pf, ps, pq in zip(preds_f, preds_s, qwen_preds):
        vote = 1 if (pf["pred_label"] + ps["pred_label"] + pq["pred_label"]) >= 2 else 0
        ens_correct += int(vote == pf["true_label"])

    # Route C: Structured Rubric with Human Review for conf < 0.85 (assuming human achieves 100% on flagged borderline)
    flagged = sum(1 for p in preds_s if (p["confidence"] or 0.0) < 0.85)
    auto_ok = sum(1 for p in preds_s if (p["confidence"] or 0.0) >= 0.85 and p["correct"])

    # Cross-model pairwise agreement matrix (5 models: NB/LR/SVM? -> LR, Qwen4, DS-Zero, DS-Few, DS-Struct)
    model_pred_map = {
        "TF-IDF+LR\n(25k监督)": ml_lr_preds,
        "Qwen4\nZero-shot": [p["pred_label"] for p in qwen_preds],
        "DeepSeek\nZero-shot": [p["pred_label"] for p in preds_z],
        "DeepSeek\n4-shot": [p["pred_label"] for p in preds_f],
        "DeepSeek\nStructured": [p["pred_label"] for p in preds_s],
    }
    names = list(model_pred_map.keys())
    agree_mat = []
    for n1 in names:
        row = []
        p1 = np.array(model_pred_map[n1])
        for n2 in names:
            p2 = np.array(model_pred_map[n2])
            row.append(round(float(np.mean(p1 == p2)), 4))
        agree_mat.append(row)

    return {
        "risk_coverage_curve": rc_curve,
        "cascaded_strategies": {
            "length_gated_zero_to_few": {
                "name": "长度门控级联（短/中 Zero-shot + 长评 4-shot）",
                "accuracy": round(cas_a_correct / len(preds_z), 4),
                "avg_tokens": round(cas_a_tokens / len(preds_z), 1),
                "avg_latency_s": round(cas_a_lat / len(preds_z), 3),
            },
            "three_model_vote_ensemble": {
                "name": "跨模型三路投票集成（DS-Few + DS-Struct + Qwen4）",
                "accuracy": round(ens_correct / len(preds_z), 4),
            },
            "confidence_gated_hitl_085": {
                "name": "置信度门控 HITL（conf<0.85 转人工复核）",
                "human_review_count": flagged,
                "human_review_rate": round(flagged / len(preds_s), 4),
                "auto_part_accuracy": round(auto_ok / max(1, len(preds_s) - flagged), 4),
                "system_effective_accuracy": round((auto_ok + flagged) / len(preds_s), 4),
            },
        },
        "pairwise_agreement": {"models": names, "matrix": agree_mat},
    }


def main() -> None:
    ds_120 = json.loads(IMDB_120_PATH.read_text(encoding="utf-8"))
    exp4 = json.loads(EXP4_PATH.read_text(encoding="utf-8"))
    samples = ds_120["samples"]

    ml_data = run_classical_ml(samples)
    qwen_data = run_qwen_zero_shot(samples)
    lr_preds = ml_data["models"]["TF-IDF + LogisticRegression"]["preds_120"]
    cal_data = compute_calibration_and_cascade(exp4, lr_preds, qwen_data["predictions"])

    payload = {
        "task": "附加任务扩展：传统监督学习基线、跨模型对照、置信度校准与级联路由仿真",
        "classical_ml": ml_data,
        "qwen4_zero_shot": qwen_data["summary"],
        "calibration_and_cascade": cal_data,
    }
    save_json(OUT_PATH, payload)
    print(f"Saved Experiment 4B extended IMDB analysis to {OUT_PATH}")


if __name__ == "__main__":
    main()
