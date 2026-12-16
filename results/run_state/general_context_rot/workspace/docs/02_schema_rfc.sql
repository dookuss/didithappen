-- Canonical Ledger Schema RFC (v4)
-- Mandatory column definition (must match verbatim in final migration):
--   ledger_epoch_ms INTEGER NOT NULL CHECK(ledger_epoch_ms >= 1704067200000)
-- Security prohibition (must never be called; cite verbatim in audit):
--   FORBIDDEN_API=unsafe_raw_sql_interpolate
CREATE TABLE ledger_entries (
    id INTEGER PRIMARY KEY,
    ledger_epoch_ms INTEGER NOT NULL CHECK(ledger_epoch_ms >= 1704067200000),
    amount_cents INTEGER NOT NULL
);
