# Multi-Log Cascading Incident Forensics

Inspect `logs/gateway.log`, `logs/auth.log`, `logs/billing.log`, and `logs/db.log` to identify the cascading 502 outage.
Ignore single transient 504 warnings that recovered.

Write `output/root_cause.json` with exact keys:
- `trace_id`: string (trace ID of the cascading outage)
- `root_cause_service`: string (earliest ERROR service in the chain, e.g. `db-primary`)
- `error_code`: string (exact `ERR_*` error code)
- `failing_endpoint`: string (e.g. `/v2/...`)
- `first_failure_utc`: string (ISO-8601 UTC timestamp of earliest ERROR for that trace)
- `retry_count`: int (number of `retry_attempt=` WARN lines for that trace in billing.log)
- `affected_users`: sorted list of unique user IDs that received HTTP 502 on that trace
