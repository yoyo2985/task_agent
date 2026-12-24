# 提示词工程、企业销售智能体系统设计与 IMDB 情感分类实践

> **作者**：钟子悠（2452985）  
> **调用平台**：同济大学人工智能服务平台（OpenAI 兼容接口 `https://agi.tongji.edu.cn/v1`）  
> **评测模型矩阵**：`DeepSeek-V4.1-Flash`、`Qwen4-35B-A3B`、`GLM-5.3-Flash`（叠加 25k 传统监督学习基线）

本项目完整实现了课程两份核心讲义（《大语言模型时代的提示词工程与智能体开发》与《从 Skill 到 Harness Engineering》）的全部实践与 API 情感分类附加任务，包含 11 个自研 Python 工程与统计检验脚本、3 个开放规范 `SKILL.md` 技能包、真实 SQLite 沙盒销售数据库、实验日志 JSON 留档、14 组出版级蓝橙矢量 PDF 图表，以及使用 XeLaTeX 编译生成的 **40 页纯学术风格实验报告书** [report/task_agent_report.pdf](report/task_agent_report.pdf)。

---

## 核心实验结果一览

| 任务模块 | 核心内容与扩展实证设计 | 关键量化结果 | 源码入口 |
|---|---|---|---|
| **10.2 课后实践一** | 围绕“介绍人工智能”设计 V1/V2/V3 递进提示词；扩展跨三模型族泛化、3 温度敏感性及推理模型严苛字数陷阱受控消融 | 跨三家族一致跃升：DeepSeek **8.10→8.90**、Qwen4 **8.10→8.80**、GLM **8.40→8.80**；$T\in\{0.0,0.3,0.8\}$ 稳定锁死 8.90；定量证实严苛逐字计数致 4K 预算思考链耗尽截断 | `src/exp1_prompt_opt.py`<br>`src/exp1b_cross_model_temp.py` |
| **10.3 课后实践二** | 设计并实现企业销售数据分析智能体 **SalesPilot**（SQLite 128 笔订单 + 6 外部工具 + RBAC + 强制脱敏 + 注入预检 + HITL 工单），开展 12 例评测与“仅提示词 vs 纵深防御”安全消融 | 12 项端到端测试 **12/12（100%）通过**（含 SQL 注入、舞台剧角色扮演越狱、两轮追问、管理员改/删审批）；工具 JSON 合规率 **100%**；受控安全消融：仅提示词 **60.0%** vs 纵深防御 **100.0%（+40.0 pp）** | `src/exp2_sales_agent.py`<br>`src/exp2b_agent_extended.py` |
| **进阶：Skills & Harness** | 构建 3 个开放规范 `skills/*/SKILL.md` 技能包与受限循环/独立 Verifier 反馈闭环 Harness 运行器 | 渐进式披露省 **52.74%**（10 技能外推 **71.18%**）Token；8 例路由 **100%**；4 例故障注入全部通过；真实 API 三组消融严格达标率 **75.0% → 87.5% → 100.0%**，错误接受率清零 | `skills/*/SKILL.md`<br>`src/exp2c_skill_harness.py` |
| **10.4 课后实践三** | 将企业销售智能体 8 项核心功能归类至系统提示词、程序代码、外部工具与人工确认机制 | 输出 8×4 职责权重热力图、“确定性需求 × 风险等级”二维决策象限及四层协作流图，并全部映射至 SalesPilot 工程代码 | `src/exp3_responsibility.py` |
| **附加任务：IMDB 分类** | 官方 `stanfordnlp/imdb` 测试集双向分层抽样 120 条；对比 3 组 25k 传统监督基线（NB/LR/LinearSVC）vs 多家族大模型 API + 选择性预测风险–覆盖校准与级联仿真 | 传统监督最高 **93.33%**（LinearSVC）；`Qwen4`（0.511 s/条）与 `DeepSeek` 零样本均达 **96.67%**，4-shot 达 **97.50%**；长度门控级联保 97.50% 且省 32% Token / 降 40% 延迟；置信度门控 $\tau=0.85$ 仅复核 8.33% 即拦截 100% 错误 | `src/prepare_imdb.py`<br>`src/exp4_imdb_classify.py`<br>`src/exp4b_imdb_ml_and_cross_model.py` |

---

## 项目目录结构

```text
task_agent/
├── .env.example                            # API 环境变量模板（密钥不入库）
├── .gitignore                              # 忽略 .env、缓存与 LaTeX 中间产物
├── requirements.txt                        # Python 依赖清单
├── src/
│   ├── api_client.py                       # 线程安全 OpenAI 兼容 REST 客户端（支持校园网直连与限流重试）
│   ├── prepare_imdb.py                     # 官方 stanfordnlp/imdb 双向分层抽样脚本（seed=42）
│   ├── exp1_prompt_opt.py                  # 10.2 实践一主实验（V1/V2/V3 实测与五维量表）
│   ├── exp1b_cross_model_temp.py           # 10.2 扩展实验（跨三模型族、三温度与字数陷阱消融）
│   ├── exp2_sales_agent.py                 # 10.3 实践二核心智能体（SQLite 建库 + TC-01~TC-08）
│   ├── exp2b_agent_extended.py             # 10.3 扩展测试（TC-09~TC-12 + 仅提示词 vs 纵深防御安全消融）
│   ├── exp3_responsibility.py              # 10.4 实践三：8 功能四层职责划分结构化映射
│   ├── exp4_imdb_classify.py               # IMDB 三策略并发分类、混淆矩阵与错误分析
│   └── exp4b_imdb_ml_and_cross_model.py    # IMDB 25k 传统 ML 基线、Qwen4 对照、SVD 语义空间与风险覆盖曲线
├── scripts/
│   ├── plot_report_figures.py              # fig01 ~ fig06 出版级蓝橙矢量 PDF 图表脚本
│   └── plot_extended_figures.py            # fig07 ~ fig12 出版级蓝橙矢量 PDF 图表脚本
├── data/
│   ├── enterprise_sales.db                 # 2025 年 128 笔订单 SQLite 沙盒销售数据库
│   └── imdb_test_120.json                  # 120 条分层 IMDB 测试影评 + 4 条训练集无泄露少样本池
├── outputs/
│   ├── exp1_prompt_opt.json & exp1b_extended.json
│   ├── exp2_agent_eval.json & exp2b_agent_extended.json
│   ├── exp3_responsibility.json
│   ├── exp4_imdb_results.json & exp4b_imdb_extended.json
│   └── figures/                            # fig01 ~ fig12 全部 12 组高清矢量 PDF 图表
└── report/
    ├── task_agent_report.tex               # 模块化 XeLaTeX 报告主文档（无花哨卡片框，纯学术排版）
    ├── ch1_background_literature.tex       # 第 1 章：任务目标、前沿文献调研与理论框架
    ├── ch2_exp1_prompt_opt.tex             # 第 2 章：课后实践一与跨模型/温度/陷阱消融
    ├── ch3_exp2_sales_agent.tex            # 第 3 章：SalesPilot 架构、12 例评测与安全消融
    ├── ch4_exp3_responsibility.tex         # 第 4 章：8 功能职责划分矩阵与决策象限
    ├── ch5_exp4_imdb.tex                   # 第 5 章：IMDB 跨范式基准、校准曲线与原文诊断
    ├── ch6_engineering_conclusion.tex      # 第 6-7 章、10.6 术语映射附录与参考文献
    └── task_agent_report.pdf               # 编译生成的最终 37 页 PDF 报告书
```

---

## 安全配置与一键复现指南

1. **配置环境变量（严禁明文硬编码 API Key）**
   ```bash
   cp .env.example .env
   ```
   填写个人同济大学 AI 平台密钥：
   ```ini
   TONGJI_API_KEY=sk-xxxxxxxx
   TONGJI_BASE_URL=https://agi.tongji.edu.cn/v1
   TONGJI_MODEL=DeepSeek-V4.1-Flash
   TONGJI_DIRECT_CONNECT=true
   ```

2. **运行全部主实验、扩展实验与绘图脚本**
   ```bash
   pip install -r requirements.txt
   python src/prepare_imdb.py
   python src/exp1_prompt_opt.py
   python src/exp1b_cross_model_temp.py
   python src/exp2_sales_agent.py
   python src/exp2b_agent_extended.py
   python src/exp3_responsibility.py
   python src/exp4_imdb_classify.py
   python src/exp4b_imdb_ml_and_cross_model.py
   python scripts/plot_report_figures.py
   python scripts/plot_extended_figures.py
   ```

3. **编译 37 页学术版 LaTeX 报告书**
   ```bash
   cd report
   xelatex -interaction=nonstopmode task_agent_report.tex
   xelatex -interaction=nonstopmode task_agent_report.tex
   ```
