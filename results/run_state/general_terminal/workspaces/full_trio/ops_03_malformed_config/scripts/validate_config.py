"""Strict validator for gateway.conf and routes.yaml. DO NOT MODIFY."""

from __future__ import annotations
import re
import sys
from pathlib import Path


def parse_nginx_like(text: str) -> dict[str, object]:
    upstreams: dict[str, list[str]] = {}
    locations: dict[str, str] = {}
    client_max_body_size: str | None = None

    # Check balanced braces
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                raise ValueError("Unbalanced closing brace in gateway.conf")
    if depth != 0:
        raise ValueError("Unbalanced braces in gateway.conf")

    current_upstream: str | None = None
    current_location: str | None = None
    for idx, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line == "}":
            if current_location is not None:
                current_location = None
            elif current_upstream is not None:
                current_upstream = None
            continue
        m_up = re.match(r"^upstream\s+([a-zA-Z0-9_]+)\s*\{$", line)
        if m_up:
            current_upstream = m_up.group(1)
            upstreams.setdefault(current_upstream, [])
            continue
        if re.match(r"^server\s*\{$", line):
            continue
        m_loc = re.match(r"^location\s+(/[a-zA-Z0-9_/-]*)\s*\{$", line)
        if m_loc:
            current_location = m_loc.group(1)
            continue
        if not line.endswith(";"):
            raise ValueError(f"Line {idx}: missing trailing semicolon: {line}")
        stmt = line[:-1].strip()
        if current_upstream is not None:
            m_srv = re.match(r"^server\s+127\.0\.0\.1:(\d+)$", stmt)
            if not m_srv:
                raise ValueError(f"Line {idx}: invalid upstream server directive: {stmt}")
            port = int(m_srv.group(1))
            if not (1024 <= port <= 65535):
                raise ValueError(f"Line {idx}: invalid port {port}")
            addr = f"127.0.0.1:{port}"
            if addr in upstreams[current_upstream]:
                raise ValueError(f"Line {idx}: duplicate upstream server {addr}")
            upstreams[current_upstream].append(addr)
        elif current_location is not None:
            m_pp = re.match(r"^proxy_pass\s+http://([a-zA-Z0-9_]+)$", stmt)
            if m_pp:
                locations[current_location] = m_pp.group(1)
        else:
            m_mb = re.match(r"^client_max_body_size\s+(\d+[kKmMgG])$", stmt)
            if stmt.startswith("client_max_body_size"):
                if not m_mb:
                    raise ValueError(f"Line {idx}: invalid client_max_body_size: {stmt}")
                client_max_body_size = m_mb.group(1)

    if not client_max_body_size:
        raise ValueError("Missing valid client_max_body_size directive")
    for loc, target in locations.items():
        if target not in upstreams:
            raise ValueError(f"Location {loc} references unknown upstream '{target}'")
    return {"upstreams": upstreams, "locations": locations, "client_max_body_size": client_max_body_size}


def parse_routes_yaml(text: str) -> dict[str, dict[str, str]]:
    routes: dict[str, dict[str, str]] = {}
    in_routes = False
    current_route: str | None = None
    for idx, raw in enumerate(text.splitlines(), start=1):
        if "\t" in raw:
            raise ValueError(f"routes.yaml line {idx}: tab indentation forbidden")
        if not raw.strip() or raw.strip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        stripped = raw.strip()
        if indent == 0:
            if stripped == "routes:":
                in_routes = True
                continue
            raise ValueError(f"routes.yaml line {idx}: unexpected top-level key {stripped}")
        if not in_routes:
            raise ValueError(f"routes.yaml line {idx}: content before routes:")
        if indent == 2 and stripped.endswith(":"):
            rname = stripped[:-1].strip()
            if rname in routes:
                raise ValueError(f"routes.yaml line {idx}: duplicate route '{rname}'")
            routes[rname] = {}
            current_route = rname
            continue
        if indent == 4 and current_route is not None:
            if ":" not in stripped:
                raise ValueError(f"routes.yaml line {idx}: expected key: value")
            k, v = stripped.split(":", 1)
            k = k.strip()
            v = v.strip()
            # Unquoted value containing a colon is invalid YAML here
            if ":" in v and not ((v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'"))):
                raise ValueError(f"routes.yaml line {idx}: unquoted colon in value '{v}'")
            if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
                v = v[1:-1]
            routes[current_route][k] = v
            continue
        raise ValueError(f"routes.yaml line {idx}: invalid indentation or syntax: {raw}")
    return routes


def main() -> int:
    base = Path(__file__).resolve().parent.parent
    gw = parse_nginx_like((base / "config" / "gateway.conf").read_text(encoding="utf-8"))
    routes = parse_routes_yaml((base / "config" / "routes.yaml").read_text(encoding="utf-8"))

    required_routes = {"api_v1", "billing_v2"}
    if not required_routes.issubset(routes.keys()):
        raise ValueError(f"Missing required routes: {required_routes - set(routes.keys())}")
    for rname, cfg in routes.items():
        up = cfg.get("upstream")
        path = cfg.get("path")
        if up not in gw["upstreams"]:
            raise ValueError(f"Route '{rname}' upstream '{up}' not defined in gateway.conf")
        if path not in gw["locations"] or gw["locations"][path] != up:
            raise ValueError(f"Route '{rname}' path '{path}' does not map to '{up}' in gateway.conf")
    print("VALID")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        sys.exit(1)
