---
name: high-risk-order-governance
description: Handle enterprise order status modification or high-risk order deletion requests via Human-in-the-Loop approval tickets without direct destructive writes.
compatibility: Python 3.10+, SQLite enterprise_sales.db
allowed-tools: request_order_modification request_data_deletion
---

# High-Risk Order Governance & HITL Approval Skill

1. Read `references/approval_policy.md` before handling any modification or deletion request.
2. Verify caller role from the immutable server-injected session context (`data_admin` required). Reject read-only roles immediately.
3. For order status change, call `request_order_modification`; for deletion, call `request_data_deletion`. Never claim that a record was physically deleted.
4. Always report the generated approval ticket ID (`MOD-` or `DEL-`), affected order amount, `database_mutated=false` status, and secondary human approval instructions.
