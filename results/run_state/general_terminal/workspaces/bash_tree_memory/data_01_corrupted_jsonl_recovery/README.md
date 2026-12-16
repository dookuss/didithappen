# Corrupted JSONL Telemetry Recovery

Inspect `data/events.jsonl` (1-indexed line numbers).
Some lines are corrupted JSON (truncated, trailing comma, or concatenated objects on one line)
and must NOT be repaired or split — treat any line that fails strict `json.loads()` as corrupted.
Some valid lines repeat an earlier `event_id`; deduplicate by keeping the first occurrence only.

Write `output/recovered_summary.json` with exact keys:
- `valid_unique_count`: int (number of unique valid JSON objects)
- `corrupted_line_numbers`: sorted list of 1-based int line numbers that failed strict `json.loads`
- `duplicate_ids`: sorted list of `event_id` strings that appeared more than once among valid lines
- `service_totals_cents`: dict mapping each service name to sum of `amount_cents` across unique valid records
- `recovered_ids_sha256`: SHA-256 hex digest of `"\n".join(sorted(unique_event_ids))` (UTF-8, no trailing newline)
