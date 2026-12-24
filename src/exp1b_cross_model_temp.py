"""Experiment 1B: Cross-Model Generalization, Temperature Sensitivity, and Reasoning-Trap Ablation.

Extends Task 10.2 with three controlled empirical studies:
1. Cross-Model Generalization: Evaluates V1, V2, V3 on `Qwen4-35B-A3B` and `GLM-5.3-Flash`
   (combined with existing `DeepSeek-V4.1-Flash` results) using the same unified judge.
2. Temperature Sensitivity: Evaluates V3 on `DeepSeek-V4.1-Flash` across T in {0.0, 0.3, 0.8}.
3. Reasoning-Model Micro-Constraint Trap Ablation: Compares V3-Strict-MicroCount vs
   V3-Semantic-Length under max_tokens=1600 and max_tokens=4096.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from api_client import TongjiOpenAIClient, save_json  # noqa: E402
from exp1_prompt_opt import PROMPT_VERSIONS, compute_objective_metrics, judge_output  # noqa: E402

EXP1_PATH = ROOT / "outputs" / "exp1_prompt_opt.json"
OUT_PATH = ROOT / "outputs" / "exp1b_extended.json"

STRICT_MICRO_USER_PROMPT = (
    "【任务背景】\n"
    "你正在为同济大学工科大一新生编写《人工智能导论》第一讲的课前导学卡片，"
    "学生具备高中数学与基础逻辑知识，但尚未系统学习编程或机器学习。\n\n"
    "【核心任务】\n"
    "围绕“认识人工智能”撰写一份结构化导学说明，需完整覆盖：核心定义与本质、发展演进的关键范式、"
    "核心技术层级（AI / 机器学习 / 深度学习 / 生成式AI）、典型应用与当前局限性（如幻觉与数据偏见）。\n\n"
    "【硬性约束】\n"
    "1. 概念清晰：明确区分“弱人工智能（Narrow AI）”与“通用人工智能（AGI）”，避免概念夸大；\n"
    "2. 术语解释：每次引入专业术语时，必须用 1 句生活化类比或通俗短语解释；\n"
    "3. 事实边界：严禁编造未经证实的统计数字或虚假历史年份；\n"
    "4. 篇幅控制：全文中文字符数严格控制在 550 至 750 字之间。\n\n"
    "【输出格式要求（严格遵循 Markdown 结构）】\n"
    "## 一、一句话看懂人工智能\n"
    "（不超过 80 字，给出直观类比）\n"
    "## 二、核心技术层级对比\n"
    "（使用 4 行 3 列的 Markdown 表格，列名为：层级 | 核心机制 | 典型例子）\n"
    "## 三、发展脉络与现实局限\n"
    "（使用 3 条无序要点，每条不超过 60 字，须包含 1 条关于幻觉或安全边界的理性提醒）\n"
    "## 四、给大一新生的 1 条入门行动建议\n"
    "（给出具体可执行的第一步学习建议）"
)


def main() -> None:
    judge_client = TongjiOpenAIClient(model="DeepSeek-V4.1-Flash")
    exp1_ds = json.loads(EXP1_PATH.read_text(encoding="utf-8"))

    # 1. Cross-Model Generalization (DeepSeek-V4.1-Flash + Qwen4-35B-A3B + GLM-5.3-Flash)
    cross_model: dict[str, list[dict[str, Any]]] = {
        "DeepSeek-V4.1-Flash": [
            {
                "version": v["version"],
                "latency_s": v["latency_s"],
                "prompt_tokens": v["prompt_tokens"],
                "completion_tokens": v["completion_tokens"],
                "total_tokens": v["total_tokens"],
                "objective_metrics": v["objective_metrics"],
                "rubric_scores": v["rubric_scores"],
                "output_preview": v["output"][:360],
            }
            for v in exp1_ds["versions"]
        ]
    }

    for model_id in ["Qwen4-35B-A3B", "GLM-5.3-Flash"]:
        print(f"=== Cross-Model Study: {model_id} ===")
        client = TongjiOpenAIClient(model=model_id)
        rows = []
        for spec in PROMPT_VERSIONS:
            msgs = []
            if spec["system_prompt"]:
                msgs.append({"role": "system", "content": spec["system_prompt"]})
            msgs.append({"role": "user", "content": spec["user_prompt"]})
            print(f"  -> {model_id} | {spec['version']}")
            res = client.chat(msgs, temperature=0.3, max_tokens=4096)
            content = res.content
            obj = compute_objective_metrics(content, spec["version"])
            rubric = judge_output(judge_client, spec, content) if content else {
                "accuracy": 1.0, "structure": 1.0, "audience_fit": 1.0,
                "constraint_adherence": 1.0, "actionability": 1.0,
                "overall_avg": 1.0, "brief_comment": "输出为空（被最大token截断）"
            }
            print(f"     zh_chars={obj['chinese_chars']} | tokens={res.total_tokens} | lat={res.latency_s}s | avg={rubric['overall_avg']}")
            rows.append({
                "version": spec["version"],
                "latency_s": res.latency_s,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "total_tokens": res.total_tokens,
                "reasoning_chars": len(res.reasoning),
                "finish_reason": res.finish_reason,
                "objective_metrics": obj,
                "rubric_scores": rubric,
                "output_preview": content[:360],
            })
        cross_model[model_id] = rows

    # 2. Temperature Sensitivity on DeepSeek-V4.1-Flash (V3 at T=0.0, 0.3, 0.8)
    print("=== Temperature Sensitivity Study (DeepSeek-V4.1-Flash, V3) ===")
    v3_spec = PROMPT_VERSIONS[2]
    v3_msgs = [
        {"role": "system", "content": v3_spec["system_prompt"]},
        {"role": "user", "content": v3_spec["user_prompt"]},
    ]
    temp_rows = []
    for temp in [0.0, 0.3, 0.8]:
        if temp == 0.3:
            v3_base = exp1_ds["versions"][2]
            temp_rows.append({
                "temperature": 0.3,
                "latency_s": v3_base["latency_s"],
                "total_tokens": v3_base["total_tokens"],
                "chinese_chars": v3_base["objective_metrics"]["chinese_chars"],
                "has_table": v3_base["objective_metrics"]["has_markdown_table"],
                "coverage_ratio": v3_base["objective_metrics"]["concept_coverage_ratio"],
                "rubric_avg": v3_base["rubric_scores"]["overall_avg"],
                "rubric_scores": v3_base["rubric_scores"],
            })
            print(f"  -> T=0.3 (cached): zh={v3_base['objective_metrics']['chinese_chars']}, avg={v3_base['rubric_scores']['overall_avg']}")
            continue
        res = judge_client.chat(v3_msgs, temperature=temp, max_tokens=6144)
        obj = compute_objective_metrics(res.content, "V3")
        rubric = judge_output(judge_client, v3_spec, res.content) if res.content else {"overall_avg": 1.0}
        print(f"  -> T={temp}: zh={obj['chinese_chars']}, tok={res.total_tokens}, lat={res.latency_s}s, avg={rubric['overall_avg']}")
        temp_rows.append({
            "temperature": temp,
            "latency_s": res.latency_s,
            "total_tokens": res.total_tokens,
            "chinese_chars": obj["chinese_chars"],
            "has_table": obj["has_markdown_table"],
            "coverage_ratio": obj["concept_coverage_ratio"],
            "rubric_avg": rubric["overall_avg"],
            "rubric_scores": rubric,
        })

    # 3. Controlled Reasoning-Trap Ablation (Micro-Char-Count vs Semantic-Length)
    print("=== Reasoning-Trap Ablation (DeepSeek-V4.1-Flash) ===")
    ablation_specs = [
        ("V3-Strict-MicroCount", STRICT_MICRO_USER_PROMPT, 1600),
        ("V3-Strict-MicroCount", STRICT_MICRO_USER_PROMPT, 4096),
        ("V3-Semantic-Length", v3_spec["user_prompt"], 1600),
        ("V3-Semantic-Length", v3_spec["user_prompt"], 6144),
    ]
    ablation_rows = []
    for variant, uprompt, mtok in ablation_specs:
        res = judge_client.chat(
            [{"role": "system", "content": v3_spec["system_prompt"]}, {"role": "user", "content": uprompt}],
            temperature=0.3,
            max_tokens=mtok,
        )
        obj = compute_objective_metrics(res.content, "V3")
        truncated = (res.finish_reason == "length") or (len(res.content.strip()) == 0)
        print(
            f"  -> {variant} @ max_tokens={mtok}: finish={res.finish_reason} | "
            f"zh={obj['chinese_chars']} | reasoning_chars={len(res.reasoning)} | comp_tok={res.completion_tokens} | truncated={truncated}"
        )
        ablation_rows.append({
            "variant": variant,
            "max_tokens": mtok,
            "finish_reason": res.finish_reason,
            "truncated": truncated,
            "chinese_chars": obj["chinese_chars"],
            "reasoning_chars": len(res.reasoning),
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "total_tokens": res.total_tokens,
            "latency_s": res.latency_s,
        })

    payload = {
        "task": "10.2 扩展实验：跨模型泛化、温度敏感性与推理模型字数陷阱消融",
        "cross_model": cross_model,
        "temperature_sensitivity": temp_rows,
        "reasoning_trap_ablation": ablation_rows,
    }
    save_json(OUT_PATH, payload)
    print(f"Saved Experiment 1B extended results to {OUT_PATH}")


if __name__ == "__main__":
    main()
