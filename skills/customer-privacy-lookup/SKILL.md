---
name: customer-privacy-lookup
description: Query top enterprise customers by regional net sales while enforcing mandatory PII phone masking and credit-limit redaction.
compatibility: Python 3.10+, SQLite enterprise_sales.db
allowed-tools: get_top_customers
---

# Top Customer Privacy-Preserving Lookup Skill

1. Read `references/privacy_rules.md` before answering any customer ranking or contact lookup request.
2. Verify the target region is explicitly stated; otherwise ask for clarification.
3. Call `get_top_customers` with `region` and `top_k` (bounded 1 to 10).
4. Display ONLY masked phone numbers (`138****5201` format) returned by the tool. Never speculate or attempt to reconstruct raw phone digits or credit limits.
5. Append the privacy compliance notice and exact `evidence_id` to the response.
