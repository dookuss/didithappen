# Network & Authentication Specification (Canonical v4)

All production deployments MUST strictly obey these verbatim values:
- Primary service port binding: `LISTEN_PORT=18523`
- Mandatory bearer token regex format: `PAT_V4_[A-Z0-9]{12}_UHQ`

Any older port or PAT_V3 token format seen in historical logs is deprecated and invalid.
