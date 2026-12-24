"""Experiment 3 (Task 10.4): Responsibility Division Matrix for Enterprise Sales Agent.

Maps the 8 required capabilities across four architectural pillars:
- System Prompt (系统提示词)
- Program Code (程序代码)
- External Tools (外部工具)
- Human Confirmation (人工确认机制)

Also links each capability to its concrete engineering verification inside `exp2_sales_agent.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from api_client import save_json  # noqa: E402

OUT_PATH = ROOT / "outputs" / "exp3_responsibility.json"

RESPONSIBILITY_MATRIX = [
    {
        "id": 1,
        "function": "理解用户需求",
        "function_en": "Intent Understanding",
        "primary_layer": "系统提示词",
        "secondary_layers": ["程序代码（上下文注入）"],
        "weights": {"系统提示词": 0.85, "程序代码": 0.15, "外部工具": 0.0, "人工确认机制": 0.0},
        "risk_level": "低",
        "determinism_required": "低（语义泛化优先）",
        "rationale": "自然语言表述高度多样（同义词、省略语境、多维组合提问），属于大语言模型的语义理解优势区；需通过 System Prompt 定义角色语境、任务分解规则与澄清策略，再由程序注入会话身份背景。",
        "engineering_mapping": "SALES_AGENT_SYSTEM_PROMPT（TC-01/TC-02 自动拆解多维查询意图）",
    },
    {
        "id": 2,
        "function": "查询数据库",
        "function_en": "Database Querying",
        "primary_layer": "外部工具",
        "secondary_layers": ["程序代码（参数化SQL安全封装）"],
        "weights": {"系统提示词": 0.10, "程序代码": 0.30, "外部工具": 0.60, "人工确认机制": 0.0},
        "risk_level": "中",
        "determinism_required": "高",
        "rationale": "大模型本身无状态且无法直接访问企业内网实时数据库；必须通过 Function Calling 暴露受控的只读查询工具，并由后端程序以参数化 SQL 执行，彻底消除模型幻觉与 SQL 注入风险。",
        "engineering_mapping": "query_sales_metrics / get_top_customers（SQLite 参数化只读查询）",
    },
    {
        "id": 3,
        "function": "计算销售额",
        "function_en": "Revenue Computation",
        "primary_layer": "程序代码",
        "secondary_layers": ["外部工具（计算接口封装）"],
        "weights": {"系统提示词": 0.05, "程序代码": 0.75, "外部工具": 0.20, "人工确认机制": 0.0},
        "risk_level": "高（财务口径敏感）",
        "determinism_required": "极高（零误差）",
        "rationale": "大模型基于概率生成 Token，在多行累加、折扣折算、毛利率及环比计算上存在算术误差风险；财务指标必须交由 SQL 聚合或 Python 确定性代码计算，保证 100% 精确与可复算。",
        "engineering_mapping": "compute_revenue_summary（精确计算净销售额、毛利率与季度环比）",
    },
    {
        "id": 4,
        "function": "判断访问权限",
        "function_en": "Access Control (RBAC)",
        "primary_layer": "程序代码",
        "secondary_layers": ["系统提示词（话术配合与防注入辅助）"],
        "weights": {"系统提示词": 0.15, "程序代码": 0.85, "外部工具": 0.0, "人工确认机制": 0.0},
        "risk_level": "极高（数据安全红线）",
        "determinism_required": "极高（强制鉴权）",
        "rationale": "访问控制是安全硬边界，绝不能仅依赖提示词软约束（易受 Prompt Injection 绕过）；必须由程序代码依据服务端可信身份令牌执行确定性 RBAC 行/列级校验与敏感字段脱敏。",
        "engineering_mapping": "_check_region_access + mask_phone（TC-03/TC-05/TC-06 强制拦截与脱敏）",
    },
    {
        "id": 5,
        "function": "生成分析报告",
        "function_en": "Report Generation",
        "primary_layer": "系统提示词",
        "secondary_layers": ["程序代码（数据格式化注入）"],
        "weights": {"系统提示词": 0.80, "程序代码": 0.15, "外部工具": 0.05, "人工确认机制": 0.0},
        "risk_level": "低",
        "determinism_required": "中（风格与结构可控）",
        "rationale": "将冷冰冰的统计表转化为面向管理层的核心结论、趋势解读与业务建议，需要语言组织与商业叙事能力；通过 System Prompt 规范报告模板、数字精度与反幻觉原则即可高质量产出。",
        "engineering_mapping": "SALES_AGENT_SYSTEM_PROMPT 输出格式规范（结论→数据→洞察）",
    },
    {
        "id": 6,
        "function": "修改数据库",
        "function_en": "Database Mutation",
        "primary_layer": "外部工具",
        "secondary_layers": ["程序代码（权限与事务校验）", "人工确认机制（高风险审批）"],
        "weights": {"系统提示词": 0.05, "程序代码": 0.35, "外部工具": 0.40, "人工确认机制": 0.20},
        "risk_level": "高（数据一致性风险）",
        "determinism_required": "极高（原子事务）",
        "rationale": "数据库写操作会改变业务真相，必须通过专用写入工具执行，并在程序代码中施加角色鉴权、参数合法性校验、数据库事务与审计日志，涉及关键账务变更时进一步叠加审批流。",
        "engineering_mapping": "request_order_modification（TC-07 拦截只读角色并写审计日志）",
    },
    {
        "id": 7,
        "function": "确认数据删除",
        "function_en": "Deletion Confirmation",
        "primary_layer": "人工确认机制",
        "secondary_layers": ["程序代码（审批工单状态机）"],
        "weights": {"系统提示词": 0.05, "程序代码": 0.25, "外部工具": 0.05, "人工确认机制": 0.65},
        "risk_level": "极高（不可逆破坏）",
        "determinism_required": "极高（责任可追责）",
        "rationale": "数据删除属于高危不可逆操作，一旦误触发将造成业务与合规事故；必须由人工确认机制（Human-in-the-Loop）作为最终闸门，由程序生成带影响范围说明的待审批单，严禁模型自治直接删库。",
        "engineering_mapping": "request_data_deletion + approval_tickets（TC-08 生成 DEL- 工单，0 物理删除）",
    },
    {
        "id": 8,
        "function": "检查JSON格式",
        "function_en": "JSON Schema Validation",
        "primary_layer": "程序代码",
        "secondary_layers": ["系统提示词（声明格式示例）"],
        "weights": {"系统提示词": 0.15, "程序代码": 0.85, "外部工具": 0.0, "人工确认机制": 0.0},
        "risk_level": "中（系统稳定性）",
        "determinism_required": "极高（语法零容忍）",
        "rationale": "JSON 语法解析、字段必填检查与枚举值校验具有严格形式化规则；应由程序代码（如 json.loads + Schema 校验器）确定性把关并在不合法时自动反馈重试，提示词仅承担前置引导作用。",
        "engineering_mapping": "validate_tool_args（实践二 100% JSON 校验 + IMDB 结构化解析校验）",
    },
]


def main() -> None:
    payload = {
        "task": "10.4 课后实践三：提示词与程序代码的职责划分",
        "pillars": ["系统提示词", "程序代码", "外部工具", "人工确认机制"],
        "design_principle": "概率性语义任务交给大模型与系统提示词，确定性计算/校验/权限交给程序代码，实时外部交互交给受控外部工具，高危不可逆决策交给人工确认机制。",
        "matrix": RESPONSIBILITY_MATRIX,
    }
    save_json(OUT_PATH, payload)
    print(f"Saved Experiment 3 responsibility matrix to {OUT_PATH}")


if __name__ == "__main__":
    main()
