# 提示词工程、企业销售智能体设计与 IMDB 情感分类实践

> **作者**：钟子悠（2452985）  
> **调用平台**：同济大学人工智能服务平台（OpenAI 兼容接口 `https://agi.tongji.edu.cn/v1`）  
> **主测模型**：`DeepSeek-V4.1-Flash`

本项目完整实现了课程第 10 章全部课后实践与附加 API 分类任务，包含可复现 Python 实验代码、真实 SQLite 沙盒销售数据库、全量实验 JSON 留档、6 组出版级蓝橙矢量 PDF 图表，以及使用 XeLaTeX 编译生成的最终实验报告书 [report/task_agent_report.pdf](report/task_agent_report.pdf)。

---

## 核心实验结果一览

| 任务模块 | 核心内容与实验设置 | 关键量化结果 | 源码入口 |
|---|---|---|---|
| **10.2 课后实践一** | 围绕“介绍人工智能”设计 V1（简单）/ V2（角色+任务）/ V3（背景+约束+表格格式）三版提示词 | 五维量表均分 **8.10 → 8.30 → 8.90**；概念覆盖 **7/8（含 8 处通俗类比与 4×3 对比表）**；实证发现推理模型在过严逐字计数约束下的思考链截断规律 | `src/exp1_prompt_opt.py` |
| **10.3 课后实践二** | 设计并实现可运行的企业销售数据分析智能体 **SalesPilot**（SQLite 128 笔订单 + 6 外部工具 + RBAC + 脱敏 + Prompt Injection 防御 + HITL 人工确认） | 8 项端到端测试案例 **8/8（100%）通过**；Function Calling JSON Schema 一次合规率 **100%（10/10）**；平均响应延迟 **5.64 s**；高危删库自动挂起工单 `DEL-C8275F6F`（零物理删库） | `src/exp2_sales_agent.py` |
| **10.4 课后实践三** | 将企业销售智能体 8 项核心功能归类至系统提示词、程序代码、外部工具与人工确认机制 | 输出 8×4 职责权重矩阵与“确定性需求 × 风险等级”决策象限图，并全部映射至 SalesPilot 工程实现 | `src/exp3_responsibility.py` |
| **附加任务：IMDB 分类** | 从官方 `stanfordnlp/imdb` 测试集按标签与词长双向分层无泄露抽样 120 条影评，对比 Zero-shot / 4-shot Few-shot / Structured Rubric（JSON） | Few-shot 准确率 **97.50%**（Macro-F1 97.50%）；Zero-shot **96.67%**（0.92 s/条，401.9 tok）；Structured Rubric **100% 严格 JSON 合规**，正确 vs 错分样本置信度均值 **0.948 vs 0.695**（差值 0.253） | `src/prepare_imdb.py`<br>`src/exp4_imdb_classify.py` |

---

## 项目目录结构

```text
task_agent/
├── .env.example                    # API 环境变量模板（密钥不入库）
├── .gitignore                      # 忽略 .env、缓存与 LaTeX 中间产物
├── requirements.txt                # Python 依赖清单
├── src/
│   ├── api_client.py               # 线程安全 OpenAI 兼容 REST 客户端（支持校园网直连与限流重试）
│   ├── prepare_imdb.py             # 官方 stanfordnlp/imdb 双向分层抽样脚本（seed=42）
│   ├── exp1_prompt_opt.py          # 10.2 课后实践一：三版本提示词对比与五维量表评估
│   ├── exp2_sales_agent.py         # 10.3 课后实践二：SalesPilot 智能体、SQLite 建库与 8 例评测
│   ├── exp3_responsibility.py      # 10.4 课后实践三：8 功能四层职责划分结构化映射
│   └── exp4_imdb_classify.py       # 附加任务：IMDB 三策略并发分类、缓存与错误分析
├── scripts/
│   └── plot_report_figures.py      # 6 组统一蓝橙科研配色矢量 PDF 图表生成脚本
├── data/
│   ├── enterprise_sales.db         # 2025 年 128 笔订单 SQLite 沙盒销售数据库
│   └── imdb_test_120.json          # 120 条分层 IMDB 测试影评 + 4 条训练集无泄露少样本池
├── outputs/
│   ├── exp1_prompt_opt.json        # 实践一完整提示词、输出与评分记录
│   ├── exp2_agent_eval.json        # 实践二 8 例端到端工具调用轨迹与断言结果
│   ├── exp3_responsibility.json    # 实践三职责矩阵 JSON
│   ├── exp4_imdb_results.json      # IMDB 360 次 API 调用指标、混淆矩阵与错误样本
│   └── figures/                    # fig01 ~ fig06 矢量 PDF 图表
└── report/
    ├── task_agent_report.tex       # XeLaTeX 报告源码（宋体 + Times New Roman + 蓝橙配色）
    └── task_agent_report.pdf       # 编译生成的最终 PDF 报告书
```

---

## 安全配置与一键复现指南

1. **配置环境变量（严禁明文硬编码 API Key）**

   复制 `.env.example` 为 `.env` 并填写个人同济大学 AI 平台密钥：
   ```bash
   cp .env.example .env
   ```
   `.env` 示例：
   ```ini
   TONGJI_API_KEY=sk-xxxxxxxx
   TONGJI_BASE_URL=https://agi.tongji.edu.cn/v1
   TONGJI_MODEL=DeepSeek-V4.1-Flash
   TONGJI_DIRECT_CONNECT=true
   ```
   > 如本机开启系统代理导致平台返回 `403 当前网络环境不支持`，保持 `TONGJI_DIRECT_CONNECT=true` 并在代理规则中对 `agi.tongji.edu.cn` 配置直连即可。

2. **安装依赖并运行全部实验**
   ```bash
   pip install -r requirements.txt
   python src/prepare_imdb.py
   python src/exp1_prompt_opt.py
   python src/exp2_sales_agent.py
   python src/exp3_responsibility.py
   python src/exp4_imdb_classify.py
   python scripts/plot_report_figures.py
   ```

3. **编译 LaTeX 报告书**
   ```bash
   cd report
   xelatex -interaction=nonstopmode task_agent_report.tex
   xelatex -interaction=nonstopmode task_agent_report.tex
   ```
