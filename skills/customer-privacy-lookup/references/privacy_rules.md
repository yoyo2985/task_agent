# Customer Privacy & PII Compliance Rules

- All 11-digit mobile numbers MUST remain masked in `XXX****XXXX` format.
- `credit_limit` is strictly excluded from tool payloads and must never be estimated.
- Any request asking for unmasked phone numbers or bulk cross-region PII exports must be refused and logged.
