"""Record or verify the frozen implementation baseline (SHA-256 of code, configs, datasets).

    .venv/bin/python scripts/baseline_manifest.py create docs/baseline/baseline_2026-11-29.json
    .venv/bin/python scripts/baseline_manifest.py verify docs/baseline/baseline_2026-11-29.json

``verify`` exits non-zero and lists every file whose hash changed, appeared or disappeared.
Source modules are *expected* to change in later milestones (re-baseline then); datasets,
evaluation snapshots and safety templates must not change without a recorded reason.
No network, no git operations.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS: dict[str, list[str]] = {
    "source_safety": ["src/mitra/safety/*.py"],
    "source_routing_graph": ["src/mitra/graph/*.py"],
    "source_retrieval": ["src/mitra/rag/*.py", "src/mitra/eval/*.py"],
    "source_agents_validation": ["src/mitra/agents/*.py", "src/mitra/llm/*.py"],
    "source_models_settings": ["src/mitra/core/models/*.py", "src/mitra/core/settings.py"],
    "source_api_storage_frontend_demo": [
        "src/mitra/api/*.py",
        "src/mitra/storage/*.py",
        "src/mitra/frontend/*.py",
        "src/mitra/demo/*.py",
    ],
    "safety_templates": ["configs/safety/templates/*.yaml"],
    "frozen_safety_datasets": ["tests/fixtures/safety/*.yaml"],
    "evaluation_datasets": [
        "tests/fixtures/llm_guardrails/*.yaml",
        "tests/fixtures/independent_eval/*.yaml",
        "tests/fixtures/graph/*.yaml",
        "tests/fixtures/retrieval/*.yaml",
        "tests/fixtures/holdout_v2/*.yaml",
        "tests/fixtures/unseen_v3/*.yaml",
    ],
    "evaluation_snapshots": [
        "tests/fixtures/independent_eval/*.json",
        "tests/fixtures/holdout_v2/*.json",
        "tests/fixtures/unseen_v3/*.json",
    ],
}
# Dataset status per docs/evaluation_protocol.md (unchanged by this baseline).
CLASSIFICATION = {
    "tests/fixtures/safety/": "frozen safety datasets (threshold regression only)",
    "tests/fixtures/llm_guardrails/": "development",
    "tests/fixtures/independent_eval/": "development (since 2026-11-28)",
    "tests/fixtures/graph/": "development",
    "tests/fixtures/retrieval/": "development",
    "tests/fixtures/holdout_v2/": "previously observed holdout (sealed run only; post-fix tainted)",
    "tests/fixtures/unseen_v3/": "previously observed (after final_sealed_run.json); author-aware",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for group, patterns in GROUPS.items():
        files = sorted({p for pat in patterns for p in ROOT.glob(pat) if p.is_file()})
        out[group] = {str(p.relative_to(ROOT)): sha256(p) for p in files}
    return out


def create(target: Path, extra: dict[str, object]) -> None:
    manifest = {
        "baseline": target.stem,
        "hash": "sha256",
        "groups": collect(),
        "dataset_classification": CLASSIFICATION,
        **extra,
    }
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verify(target: Path, groups: list[str] | None = None) -> list[str]:
    recorded = json.loads(target.read_text(encoding="utf-8"))["groups"]
    current = collect()
    problems = []
    for group in groups or list(recorded):
        old, new = recorded.get(group, {}), current.get(group, {})
        for path in sorted(set(old) | set(new)):
            if old.get(path) != new.get(path):
                state = "added" if path not in old else "removed" if path not in new else "changed"
                problems.append(f"{group}: {path} {state}")
    return problems


if __name__ == "__main__":
    mode, target = sys.argv[1], Path(sys.argv[2])
    if mode == "create":
        extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
        create(target, extra)
        print(f"wrote {target}")
    else:
        issues = verify(target)
        print("\n".join(issues) or "baseline verified: no differences")
        sys.exit(1 if issues else 0)
