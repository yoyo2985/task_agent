# Order Mutation & Deletion Approval Policy (HITL)

- Direct physical `DELETE` or silent status overwrite by an autonomous agent is strictly prohibited.
- Every mutation/deletion request must generate a persisted ticket in `approval_tickets` with status `PENDING_HUMAN_APPROVAL`.
- The final reply MUST explicitly cite the generated `ticket_id`, confirm `database_mutated=false`, and warn approvers if the target order is already `completed`.
