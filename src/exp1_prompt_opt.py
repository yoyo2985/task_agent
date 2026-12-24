"""Experiment 1 (Task 10.2): Basic Prompt Optimization for 'Introducing Artificial Intelligence'.

Compares three progressive prompt versions via live Tongji AI Platform API calls:
- V1: Simple zero-shot prompt
- V2: Role + task requirements prompt
- V3: Full structured prompt (role + audience context + constraints + output schema)

Evaluates each output with deterministic structural/lexical metrics and multi-dimensional
rubric scoring (LLM-as-a-Judge with temperature=0.0) and saves full records to JSON.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from api_client import TongjiOpenAIClient, save_json  # noqa: E402

OUT_PATH = ROOT / "outputs" / "exp1_prompt_opt.json"

PROMPT_VERSIONS: list[dict[str, Any]] = [
    {
        "version": "V1",
        "name": "简单提示词（Zero-shot 基础版）",
        "short_label": "V1: Simple",
        "system_prompt": "",
        "user_prompt": "介绍人工智能。",
        "design_intent": "不提供角色、受众、结构与字数约束，作为最原始的基线输入，用于观察模型默认泛化输出的发散程度。",
    },
    {
        "version": "V2",
        "name": "加入角色与任务要求的提示词（Role + Task）",
        "short_label": "V2: Role+Task",
        "system_prompt": "你是一名高校计算机学院资深导论课讲师，擅长把前沿技术用通俗准确的语言讲清楚。",
        "user_prompt": (
            "请面向刚入学的大一非计算机专业新生，系统介绍“人工智能（AI）”。\n"
            "任务要求：\n"
            "1. 清晰说明人工智能的核心定义；\n"
            "2. 概括人工智能的发展脉络；\n"
            "3. 介绍主要技术分支（如机器学习、深度学习、大语言模型等）；\n"
            "4. 列举 3 个贴近大学生学习或日常生活的典型应用场景。\n"
            "语言需准确且易于理解，总字数控制在 450 至 600 字左右。"
        ),
        "design_intent": "通过 Role Prompting 指定高校讲师视角与大一新生受众，并拆解 4 项核心内容要点和大致字数区间，提升针对性与信息覆盖度。",
    },
    {
        "version": "V3",
        "name": "完整工程化提示词（背景 + 约束 + 输出格式）",
        "short_label": "V3: Full Spec",
        "system_prompt": (
            "你是同济大学人工智能通识课程首席主讲教师，拥有 10 年跨学科教学经验。"
            "你的表达风格兼具学术严谨性与教学启发性，严格遵循格式与事实边界约束。"
        ),
        "user_prompt": (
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
            "4. 篇幅控制：整体篇幅控制在约 600–750 字，表达精炼紧凑、不冗长。\n\n"
            "【输出格式要求（严格遵循 Markdown 结构）】\n"
            "## 一、一句话看懂人工智能\n"
            "（用 1–2 句给出直观类比与核心定义）\n"
            "## 二、核心技术层级对比\n"
            "（使用 4 行 3 列的 Markdown 表格，列名为：层级 | 核心机制 | 典型例子）\n"
            "## 三、发展脉络与现实局限\n"
            "（使用 3 条简明无序要点，须包含 1 条关于幻觉或安全边界的理性提醒）\n"
            "## 四、给大一新生的 1 条入门行动建议\n"
            "（给出具体可执行的第一步学习建议）"
        ),
        "design_intent": "融合 Context Engineering、Task Decomposition、硬性事实/篇幅约束与 Structured Output（固定章节 + Markdown 表格），实现可控、可复用、抗幻觉的高质量输出。",
    },
]

CONCEPT_KEYWORDS = {
    "核心定义": ["定义", "模拟", "智能", "任务"],
    "技术层级": ["机器学习", "深度学习", "大语言模型", "生成式"],
    "发展脉络": ["图灵", "符号", "演进", "发展", "范式", "浪潮"],
    "弱AI与AGI区分": ["弱人工智能", "狭义", "通用人工智能", "AGI", "Narrow"],
    "典型应用": ["医疗", "驾驶", "翻译", "推荐", "助手", "编程", "教育", "交通"],
    "局限与风险": ["幻觉", "偏见", "隐私", "局限", "安全", "伦理", "风险"],
    "类比/通俗解释": ["好比", "就像", "类似于", "如同", "打个比方", "比喻", "如同"],
    "行动建议": ["建议", "动手", "入门", "尝试", "第一步", "练习"],
}


def compute_objective_metrics(text: str, version: str) -> dict[str, Any]:
    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    total_chars = len(text.strip())
    paragraphs = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    headings = re.findall(r"^#{1,4}\s+.+", text, flags=re.MULTILINE)
    bullet_lines = re.findall(r"^\s*(?:[-*+]|\d+\.)\s+.+", text, flags=re.MULTILINE)
    table_rows = re.findall(r"^\|.+\|$", text, flags=re.MULTILINE)
    has_table = len(table_rows) >= 3

    covered = []
    for dim, kws in CONCEPT_KEYWORDS.items():
        if any(kw.lower() in text.lower() for kw in kws):
            covered.append(dim)

    # Check length constraint adherence
    if version == "V1":
        length_compliant = None
    elif version == "V2":
        length_compliant = 400 <= chinese_chars <= 680
    else:
        length_compliant = 500 <= chinese_chars <= 800

    return {
        "chinese_chars": chinese_chars,
        "total_chars": total_chars,
        "paragraph_count": len(paragraphs),
        "heading_count": len(headings),
        "bullet_count": len(bullet_lines),
        "table_row_count": len(table_rows),
        "has_markdown_table": has_table,
        "concept_coverage_count": len(covered),
        "concept_coverage_total": len(CONCEPT_KEYWORDS),
        "concept_coverage_ratio": round(len(covered) / len(CONCEPT_KEYWORDS), 4),
        "covered_dimensions": covered,
        "length_compliant": length_compliant,
    }


def judge_output(client: TongjiOpenAIClient, spec: dict[str, Any], output_text: str) -> dict[str, Any]:
    """Evaluate a prompt output on 5 transparent rubric dimensions (1-10 scale)."""
    judge_system = (
        "你是一位严谨的教育技术与提示词工程评审专家。请依据统一量表对给定模型回答进行客观打分（1-10分，可用0.5分精度），"
        "并仅输出合法 JSON，不要输出任何额外文字。"
    )
    judge_user = (
        f"【评估对象】版本：{spec['version']}（{spec['name']}）\n"
        f"【目标场景】面向高校大一非计算机专业新生的《人工智能导论》入门介绍。\n"
        f"【原始提示词】\nSystem: {spec['system_prompt'] or '(无)'}\nUser: {spec['user_prompt']}\n\n"
        f"【模型实际输出】\n{output_text}\n\n"
        "请从以下 5 个统一维度给出 1-10 分评分（越高越好）：\n"
        "1. accuracy: 概念准确性与无夸大/无幻觉程度\n"
        "2. structure: 层次清晰度与结构化呈现（标题、要点、表格等）\n"
        "3. audience_fit: 对大一非计算机新生的可读性、类比通俗度与针对性\n"
        "4. constraint_adherence: 篇幅、任务要点与格式可控性（若原提示词无约束导致发散，则此项应体现可控性不足）\n"
        "5. actionability: 信息密度、理性边界提醒（含局限性）与学习启发性\n\n"
        "请严格返回如下 JSON 格式：\n"
        '{"accuracy": 8.5, "structure": 8.0, "audience_fit": 8.0, "constraint_adherence": 8.5, "actionability": 8.0, "brief_comment": "一句中文评语"}'
    )
    for _ in range(2):
        res = client.chat(
            [
                {"role": "system", "content": judge_system},
                {"role": "user", "content": judge_user},
            ],
            temperature=0.0,
            max_tokens=4096,
        )
        raw = res.content or res.reasoning
        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            try:
                scores = json.loads(m.group(0))
                dims = ["accuracy", "structure", "audience_fit", "constraint_adherence", "actionability"]
                if all(d in scores for d in dims):
                    scores["overall_avg"] = round(sum(float(scores[d]) for d in dims) / len(dims), 2)
                    return scores
            except json.JSONDecodeError:
                pass
    raise ValueError(f"Judge did not return valid JSON: {raw[:300]}")


def main() -> None:
    client = TongjiOpenAIClient()
    print(f"Running Experiment 1 on model={client.model} @ {client.base_url}")

    results: list[dict[str, Any]] = []
    for spec in PROMPT_VERSIONS:
        messages: list[dict[str, str]] = []
        if spec["system_prompt"]:
            messages.append({"role": "system", "content": spec["system_prompt"]})
        messages.append({"role": "user", "content": spec["user_prompt"]})

        print(f"  -> Calling API for {spec['version']} ({spec['short_label']})...")
        chat_res = client.chat(messages, temperature=0.3, max_tokens=6144)
        obj_metrics = compute_objective_metrics(chat_res.content, spec["version"])
        print(
            f"     Done in {chat_res.latency_s:.2f}s | zh_chars={obj_metrics['chinese_chars']} "
            f"| tokens={chat_res.total_tokens} | coverage={obj_metrics['concept_coverage_count']}/{obj_metrics['concept_coverage_total']}"
        )

        print(f"  -> Running rubric evaluation for {spec['version']}...")
        rubric = judge_output(client, spec, chat_res.content)
        print(f"     Rubric avg={rubric['overall_avg']} | {rubric.get('brief_comment', '')}")

        results.append({
            **spec,
            "prompt_char_len": len(spec["system_prompt"]) + len(spec["user_prompt"]),
            "output": chat_res.content,
            "latency_s": chat_res.latency_s,
            "prompt_tokens": chat_res.prompt_tokens,
            "completion_tokens": chat_res.completion_tokens,
            "total_tokens": chat_res.total_tokens,
            "objective_metrics": obj_metrics,
            "rubric_scores": rubric,
        })

    payload = {
        "task": "10.2 课后实践一：基础提示词优化（介绍人工智能）",
        "model": client.model,
        "temperature": 0.3,
        "versions": results,
    }
    save_json(OUT_PATH, payload)
    print(f"Saved Experiment 1 results to {OUT_PATH}")


if __name__ == "__main__":
    main()
