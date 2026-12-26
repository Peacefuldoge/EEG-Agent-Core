[中文项目说明](README.zh-CN.md) · [中文可视化指南](docs/visualization.zh-CN.md)

# EEG-Agent Core (v0.4.1)

UI-agnostic EEG scientific processing tools with **optional** LangGraph execution strategies (`plan-execute`, `react`, `rewoo`), persistent sessions/checkpoints, HITL approval, paired QC reports, standardized metadata sidecars, and optional **`EEG-Agent-RAG`** literature/guideline retrieval.

This package remains independent of Chainlit, CLI, vLLM, and downloaded model weights. Interactive interfaces live in [`EEG-Agent-UI`](https://github.com/Peacefuldoge/EEG-Agent-UI), and hybrid literature/protocol retrieval lives in [`EEG-Agent-RAG`](https://github.com/Peacefuldoge/EEG-Agent-RAG).

## Documentation

| Document | Description |
| --- | --- |
| [README.zh-CN.md](README.zh-CN.md) | Chinese overview, architecture, API, and usage guide |
| [docs/README_V040.md](docs/README_V040.md) | v0.4.0 extensions: QC tools, batch preprocessing, 6 connectivity metrics, caching, parallel steps |
| [docs/README_QC_METADATA.md](docs/README_QC_METADATA.md) | v0.4.1 paired pre/post QC reports and standardized `output_metadata.json` |
| [docs/README_FEATURES.md](docs/README_FEATURES.md) | 34 handcrafted per-window/channel EEG features (`extract_features`) |
| [docs/README_RUNTIME.md](docs/README_RUNTIME.md) | Streamed events, HITL approvals, parameter editing, and checkpoint recovery |
| [docs/visualization.zh-CN.md](docs/visualization.zh-CN.md) | 17-plot visualization guide (`eeg_visualization.py`) |
| [docs/compare_signal_quality.md](docs/compare_signal_quality.md) | Cross-version dataset signal quality comparison script |
| [docs/CHANGELOG_FEATURES.md](docs/CHANGELOG_FEATURES.md) | Feature extraction changelog |
| [docs/MIGRATION.md](docs/MIGRATION.md) | Split from monolithic v0.2 into Core + UI |

## Repository Structure

```text
EEG-Agent-Core/
├── eeg_agent/                   # Main Python package
│   ├── __init__.py              # Public lazy-loaded API
│   ├── tools.py                 # 12 allowlisted EEG tools + dynamic register_tool()
│   ├── schema.py                # Strict Pydantic argument/plan schemas (incl. RagRetrieveArgs)
│   ├── rag.py                   # Zero-dependency stdlib RAGClient & lookup_eeg_evidence tool
│   ├── session.py               # Persistent EEGSession, streaming, HITL, RAG wiring
│   ├── adapter.py               # Optional LangGraph builder
│   ├── strategies.py            # plan-execute, react, rewoo StateGraphs
│   ├── model.py                 # OpenAI-compatible LLM adapter (e.g. Qwen3/vLLM)
│   ├── execution.py             # Safe reference binding & step execution
│   ├── workflow_support.py      # Dependency scheduling & read-only parallelism
│   ├── features.py              # 34 handcrafted EEG features
│   ├── connectivity.py          # pearson, coh, imcoh, plv, pli, wpli
│   ├── qc.py                    # Non-destructive EEG QC
│   ├── science.py               # Scientific guardrails & parameter reviews
│   ├── quality_reports.py       # Paired pre/post QC & standardized output metadata
│   ├── batch.py                 # Resumable file-level batch preprocessing
│   ├── persistence.py           # SQLite session & run store
│   ├── reproducibility.py       # Content-addressed SHA-256 cache & provenance
│   └── resources/               # Packaged channel layouts & output metadata schema
├── eeg_universal.py             # Universal preprocessing engine & CLI (py-module)
├── eeg_visualization.py         # 17-plot visualization & report engine (py-module)
├── channel_layout.py            # Channel layout helper (py-module)
├── configs/                     # Source electrode layout JSONs (standard_26/64, hydrocel)
├── data/
│   └── TDBRAIN_MDD_HC.csv       # TDBRAIN label metadata table
├── docs/                        # Versioned specs, guides, and changelogs
├── examples/                    # Synthetic demo NPZ & runnable examples
├── notebooks/                   # Analysis & visualization gallery notebooks
├── scripts/
│   ├── compare_strategies.py    # Benchmark all three LangGraph strategies
│   ├── healthcheck.py           # Local runtime healthcheck
│   ├── smoke_tool_call.py       # Quick LLM tool-calling smoke script
│   ├── compat/                  # FC_graph.py / FC_Matrix.py compatibility entrypoints
│   └── datasets/                # Batch & dataset-specific scripts (preprocess_datasets, compare_signal_quality, *_FINAL)
├── legacy/                      # Historical notebooks & scripts archive
└── tests/                       # Scientific, visualization, and agent unit tests
```

## Installation

```bash
conda activate eeg_agent
pip install -e .                 # Core scientific tools only (no UI, no LLM, no extra RAG deps)
pip install -e ".[viz]"          # Add Matplotlib plotting
pip install -e ".[agent]"        # Add LangGraph, SQLite checkpoints, OpenAI client, Matplotlib
pip install -e ".[connectivity]" # Optional MNE-Connectivity backend
pip install -e ".[dev]"          # Test & notebook tooling
```

## Quick Start: Scientific Tools (No UI or LLM)

```python
from eeg_agent import EEGTools

tools = EEGTools(data_root="examples/demo_npz", output_root="agent_runs")
print(tools.invoke("inspect_eeg", {"source": "examples/demo_npz/synthetic_TDBRAIN.npz"}))
print(tools.invoke("assess_eeg_quality", {"source": "examples/demo_npz/synthetic_TDBRAIN.npz"}))
print(tools.invoke("extract_features", {"source": "examples/demo_npz/synthetic_TDBRAIN.npz", "max_windows": 12}))
```

Built-in tools: `inspect_eeg`, `assess_eeg_quality`, `propose_preprocessing`, `validate_eeg`, `preprocess_eeg`, `batch_preprocess`, `compare_eeg_quality`, `inspect_output_metadata`, `analyze_spectrum`, `analyze_connectivity` (`pearson`, `coh`, `imcoh`, `plv`, `pli`, `wpli`), `extract_features`, and `visualize_eeg`.

## Optional `EEG-Agent-RAG` Integration

`eeg_agent/rag.py` uses Python's standard library (`urllib.request`) with zero extra dependencies. Configure environment variables or pass `rag_base_url` / `rag_api_key` to `EEGSession`:

```bash
export EEG_RAG_BASE_URL=http://127.0.0.1:8010
export EEG_RAG_API_KEY=<matches RAG_API_KEY if enabled>
```

```python
from eeg_agent import EEGSession

session = EEGSession(
    data_root="examples/demo_npz",
    output_root="agent_runs",
    rag_base_url="http://127.0.0.1:8010",
)
print(session.rag_enabled)  # True
res = session.query_rag("50 Hz notch filter resting-state EEG", top_k=5)
print(res["citations"])
```

When enabled, `lookup_eeg_evidence` (`parallel_safe=True`) is automatically registered in `session.tools` so agents can retrieve protocol/literature excerpts and cite `[S1]`, `[S2]` in explanations.

## Optional LangGraph Agent & Runtime

```python
from langchain_openai import ChatOpenAI
from eeg_agent import EEGTools, build_agent

model = ChatOpenAI(
    model="qwen3-8b",
    base_url="http://127.0.0.1:8000/v1",
    api_key="EMPTY",
    temperature=0,
)
tools = EEGTools("examples/demo_npz", "agent_runs")
graph = build_agent(strategy="rewoo", model=model, tools=tools)
```

For managed execution with token streaming, durable SQLite chat/run history, checkpoint recovery, and HITL approvals with editable parameters (requiring explicit re-approval), use `EEGSession`. See [docs/README_RUNTIME.md](docs/README_RUNTIME.md).

## Dataset Scripts & Quality Comparison

Dataset-specific and batch scripts live under `scripts/datasets/`:

- `scripts/datasets/preprocess_datasets.py` — Multi-dataset batch preprocessing (`PRED_CT`, `HBN`, `MODMA`, `LEMON`, `TDBRAIN`, `TDBRAIN_V3_2`).
- `scripts/datasets/compare_signal_quality.py` — Paired cross-version signal quality comparison (see [docs/compare_signal_quality.md](docs/compare_signal_quality.md)).
- `scripts/datasets/{HBN,MODMA,PREDCT,TDBRAIN}_FINAL.py` — Dataset-specific reference adapters (`TDBRAIN_FINAL.py` reads `data/TDBRAIN_MDD_HC.csv` by default).
- `scripts/compat/{FC_graph,FC_Matrix}.py` — Backward-compatible connectivity plotting entrypoints.

## Tests

```bash
python -m pytest -q tests
```

Synthetic example inputs live under `examples/demo_npz/`. They are generated data, not clinical samples.

## Benchmark Strategies

```bash
python scripts/compare_strategies.py \
  --data-root /mnt/d/EEG --input /mnt/d/EEG/sub01.edf \
  --task "Inspect, compute spectral power and explain results" \
  --output-root ./benchmarks/local_runs
```

Built-in 26/64 and HydroCel electrode layout JSONs are packaged inside `eeg_agent/resources/`:

```python
from eeg_agent import channel_config_path
print(channel_config_path("standard_26"))
```
