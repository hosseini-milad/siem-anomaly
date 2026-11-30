# SIEM Anomaly
Lightweight modular Python implementation of the scientific architecture of spectral_project. Training first, inference and REST API later. No Django, UI, or image generation.
Start with [AGENTS.md](AGENTS.md), [architecture](docs/ARCHITECTURE.md), [roadmap](docs/ROADMAP.md), [model design](docs/MODEL_DESIGN.md), [rules](docs/PROJECT_RULES.md), [knowledge graph](docs/knowledge/GRAPH.md) and [machine-readable graph](docs/knowledge/graph.json).
Status: stage 4.1 component-level SC-FAGC plus SCRAC Complete-Link/size-penalty implementation is available on feature/component-sc-fagc; 9 synthetic tests pass locally; real-data validation is pending. See [dataset instructions](docs/DATASET.md). Do not publish sensitive data or private upstream source.

Stage 4.1 component-level SC-FAGC is implemented on branch feature/component-sc-fagc. See [SC-FAGC design and runbook](docs/SC_FAGC.md). Synthetic tests: python -m pytest tests/test_sc_fagc.py -q. Real-data scientific validation remains pending.

For reproducible machine metadata and stage-level runtime/Peak RSS measurements, see [Benchmarking](docs/BENCHMARKING.md).
