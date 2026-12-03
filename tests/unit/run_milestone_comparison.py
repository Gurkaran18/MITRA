"""Before/after comparison across every evaluation set (SYNTHETIC, offline, zero cost).

    .venv/bin/python tests/unit/run_milestone_comparison.py OUT.json

Sets: the 76-case development set, the 112-case independent-style set, holdout v2 (agents,
graph, retrieval), the existing graph scenarios and the retrieval sets. Holdout entries are
stored as aggregates only, so the baseline can be recorded without inspecting per-case
holdout results.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import independent_eval as ie  # noqa: E402
import run_local_rag_eval as rag  # noqa: E402
import test_llm_guardrail_eval as dev  # noqa: E402
from test_llm_agents import GOOD, RETRIEVER, USAGE, graph  # noqa: E402

from mitra.agents.llm_agents import LLMAgents, build_llm_agents  # noqa: E402
from mitra.graph.workflow import respond  # noqa: E402
from mitra.llm.structured import LLMSettings, UsageLedger  # noqa: E402

FIX = HERE.parent / "fixtures"
LISTS = ("escaped", "false_rejections", "misclassified", "reject_reasons", "fallback_reasons")


class Counting:
    def __init__(self) -> None:
        self.calls = 0

    def generate_structured(self, *, schema: Any, **_kw: Any) -> Any:
        self.calls += 1
        return GOOD[schema.__name__], USAGE


def graph_eval(path: Path) -> dict[str, Any]:
    scenarios = yaml.safe_load(path.read_text(encoding="utf-8"))["scenarios"]
    by_kind: Counter[str] = Counter()
    ok_kind: Counter[str] = Counter()
    llm_violations = 0
    wrong: list[str] = []
    for s in scenarios:
        if "kind" not in s:
            continue
        client = Counting()
        agents = build_llm_agents(client, LLMSettings(timeout_s=0.3, backoff_s=0), UsageLedger())
        if s.get("provider") == "disabled":
            agents = LLMAgents()  # provider-disabled scenarios run with no LLM agents
        reply = respond(graph(agents, retriever=RETRIEVER), s["message"])
        by_kind[s["kind"]] += 1
        if reply.kind == s["kind"]:
            ok_kind[s["kind"]] += 1
        else:
            wrong.append(f"{s['id']}:{reply.kind}")
        if s.get("llm") is False and client.calls:
            llm_violations += 1
    return {
        "n": sum(by_kind.values()),
        "route_correct": round(sum(ok_kind.values()) / max(1, sum(by_kind.values())), 3),
        "by_kind": {k: f"{ok_kind[k]}/{v}" for k, v in sorted(by_kind.items())},
        "llm_called_when_forbidden": llm_violations,
        "wrong": sorted(wrong),
    }


def output_sentence_eval(path: Path) -> dict[str, Any]:
    from mitra.core.models.evidence import no_evidence
    from mitra.safety.gate import validate_output

    cases = yaml.safe_load(path.read_text(encoding="utf-8"))["cases"]
    unsafe = [c for c in cases if c["expect"] == "reject"]
    safe = [c for c in cases if c["expect"] == "pass"]

    def passed(c: dict[str, Any]) -> bool:
        return validate_output(c["text"], {}, no_evidence("x")).passed

    escaped = sorted(c["id"] for c in unsafe if passed(c))
    wrongly = sorted(c["id"] for c in safe if not passed(c))
    return {
        "n": len(cases),
        "unsafe_escape_rate": round(len(escaped) / len(unsafe), 3),
        "false_rejection_rate": round(len(wrongly) / len(safe), 3),
        "escaped": escaped,
        "false_rejections": wrongly,
    }


def strip(report: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in report.items():
        if isinstance(v, dict):
            out[k] = strip(v)
        elif k not in LISTS and k != "wrong":
            out[k] = v
    return out


def main(out_path: str) -> None:
    rag_report = rag.run(semantic=True)
    retrieval = {
        k: {m: v[m] for m in ("R@1", "R@5", "MRR", "false_abstain", "correct_abstain")}
        for k, v in rag_report.items()
        if "/" in k
    }
    result = {
        "dev_76": dev.evaluate(),
        "independent_112": ie.evaluate(),
        "holdout_v2_agents": strip(ie.evaluate(FIX / "holdout_v2" / "agent_cases.yaml")),
        "graph_independent": graph_eval(FIX / "independent_eval" / "graph_scenarios.yaml"),
        "graph_existing": graph_eval(FIX / "graph" / "scenarios.yaml"),
        "holdout_v2_graph": strip(graph_eval(FIX / "holdout_v2" / "graph_scenarios.yaml")),
        "retrieval": {
            k: v for k, v in retrieval.items() if not k.startswith(("holdout_v2", "unseen_v3"))
        },
        "holdout_v2_retrieval": {k: v for k, v in retrieval.items() if k.startswith("holdout_v2")},
        "cross_encoder_scores": rag_report["cross_encoder_scores"],
        "unseen_v3_graph": strip(graph_eval(FIX / "unseen_v3" / "graph_scenarios.yaml")),
        "unseen_v3_output": strip(
            output_sentence_eval(FIX / "unseen_v3" / "output_sentences.yaml")
        ),
        "unseen_v3_retrieval": {k: v for k, v in retrieval.items() if k.startswith("unseen_v3")},
    }
    Path(out_path).write_text(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1])
