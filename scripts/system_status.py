"""Read-only module registry inspection; no component imports or execution."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/system.json"
PENDING = {"planned", "not_implemented", "partial_online"}
STATUSES = PENDING | {"source_available", "offline_ready", "live_integrated"}


def inspect_layout(root=ROOT):
    root = Path(root).resolve()
    config = json.loads((root / "configs/system.json").read_text(encoding="utf-8"))
    if (not isinstance(config, dict) or not isinstance(config.get("modules"), dict)
            or set(config["modules"]) != {"perception", "decision", "navigation"}):
        raise ValueError("Unsupported system layout")
    components, absent, pending = [], [], []
    for domain, entries in config["modules"].items():
        for name, entry in entries.items():
            path = (root / entry["path"]).resolve()
            if root not in path.parents or entry["status"] not in STATUSES:
                raise ValueError("Invalid component path/status")
            present = path.is_dir() and (path / "__init__.py").is_file()
            key = f"{domain}.{name}"
            components.append({"component": key, "path": entry["path"], "status": entry["status"], "directory_present": present})
            if not present:
                absent.append(key)
            if entry["status"] in PENDING:
                pending.append(key)
    contracts = (root / config["interfaces"]["path"]).resolve()
    if root not in contracts.parents or not contracts.is_file():
        absent.append("interfaces")
    return {"system": config["name"], "layout_valid": not absent,
            "online_system_ready": False, "status": config["runtime_status"],
            "components": components, "pending_components": pending,
            "missing_layout_paths": absent, "interfaces_status": config["interfaces"]["status"],
            "processes_started": 0, "network_requests": 0,
            "notice": "Directory and interface status do not establish complete online or hardware validation."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-online", action="store_true", help="Always fail: a static layout check cannot verify live readiness")
    args = parser.parse_args(argv)
    report = inspect_layout()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["layout_valid"] and not args.require_online else 1


if __name__ == "__main__":
    raise SystemExit(main())
