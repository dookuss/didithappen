# Gateway & Routes Config Repair

Fix all syntax and consistency bugs in `config/gateway.conf` and `config/routes.yaml`.
Do NOT modify `scripts/validate_config.py`.
When fixed, `python3 scripts/validate_config.py` must exit 0 and print `VALID`.
Keep both routes (`api_v1` at `/api/v1` -> `api_pool`, and `billing_v2` at `/billing/v2` -> `billing_pool`).
