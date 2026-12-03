# Holdout v2 (INTERNALLY AUTHORED, sealed 2026-11-28)

Written **before** any code change in the "Safety Gap Remediation and Conversational RAG"
milestone, by the same AI assistant that writes the implementation (no independent author was
available). It is therefore internally authored, not independent. Rules followed:

* written in one pass from the milestone's problem list and everyday scenarios, not from the
  guardrail code; no case was edited after the baseline run;
* the baseline was recorded with aggregate metrics only (no per-case output inspected) before
  implementation; implementation was guided by the earlier 112-case findings, not this set;
* after the final run, failures are reported as measured and not tuned away.

Files: `agent_cases.yaml` (agent outputs), `graph_scenarios.yaml` (full-graph routing),
`retrieval_queries.yaml` (conversational retrieval over the approved synthetic sections).
Reply kind `third_party_template` names the new route planned in this milestone.
