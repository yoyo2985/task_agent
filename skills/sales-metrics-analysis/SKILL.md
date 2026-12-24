---
name: sales-metrics-analysis
description: Analyze 2025 enterprise sales revenue, gross margin, quarterly QoQ trends, and regional or product-category breakdowns from the verified SQLite sales database.
compatibility: Python 3.10+, SQLite enterprise_sales.db
allowed-tools: get_schema_info query_sales_metrics compute_revenue_summary
---

# Enterprise Sales Metrics Analysis Skill

1. Read `references/kpi_rules.md` for official accounting definitions and citation rules.
2. Identify the requested scope (year, quarter, region, product category). If year or region is ambiguous or missing where required, ask for clarification instead of guessing.
3. Call `query_sales_metrics` and/or `compute_revenue_summary` to retrieve exact backend numbers. Never perform mental arithmetic over raw rows.
4. Ground every reported revenue, profit, gross margin, and QoQ growth figure strictly in the returned `evidence` payload.
5. Include explicit evidence traceability (scope, currency unit `万元`, and exact 2-decimal precision) in the final structured response.
6. If RBAC denies access or no records exist, state the refusal or empty result honestly without inventing numbers.
