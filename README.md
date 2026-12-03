# capstone-project

TAKWEEN AI: converts P&ID drawings into an editable, simulation-ready digital twin.

## Project structure and stages

| Folder | Stage | Status |
|---|---|---|
| `preprocessing/` | Stage 01: drawing upload and preparation (PDF conversion, enhancement, noise removal, skew correction) | In progress |
| `vision/` | Stage 02: computer vision (M1 symbol detection, M2 line detection, M3 crossing vs. junction) | Started (first step: data) |
| `ocr_nlp/` | Stage 02: OCR and text understanding (M5) | Not started |
| `graph/` | Stage 03: graph reconstruction (M4) | Not started |
| `schemas/` | Canonical schema and API contracts | Not started |
| `data_gen/` | HydroPID generator from WNTR seeds | Not started |
| `sim/` | Stage 05: simulation (WNTR / EPANET) | Not started |
| `ml/` | Stage 06: PCAV (M7 and confidence calibration) | Not started |
| `rag/` | Retrieval (bge-m3 and BM25) | Not started |
| `agent/` | Stage 07: agent (LangGraph) | Not started |
| `api/` | FastAPI service | Not started |
| `web/` | Frontend (React) | Not started |
| `eval/` | Metrics and comparisons | Not started |
| `fixtures/` | Test data | Not started |
| `tests/` | Unit and integration tests | Not started |
| `docs/` | Documentation and license files | Not started |
| `data/` | Datasets (not uploaded to Git) | - |

## Git branches

- `main`: the released version.
- `dev`: integration.
- `feat/<area>-<name>`: one branch per task.

## Current run command (Stage 01)

```
python preprocessing/preprocess.py data/samples/file_name.pdf
```
Results are written to the `output/` folder.
