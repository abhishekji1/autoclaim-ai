# LEDGER: AutoClaim AI v1 (tier L)

| ID | Task | Owner | Depends | Status | Artifact / evidence |
|---|---|---|---|---|---|
| T1 | Intake: datasets, licences, accounts | chief of staff | none | complete | docs/DATA.md; owner decisions below |
| T2 | Training notebook + smoke run | ML engineer | T1 | complete | training/; Kaggle `kabhishekk1/autoclaim-ai-train-smoke` v1 COMPLETE (T4) |
| T3 | Full training run (damage + parts) | ML engineer | T2 | complete | Kaggle v1 COMPLETE 22:55Z; damage test mask mAP50 0.736, parts 0.859 (docs/MODEL_CARD.md) |
| T4 | Core app/ + Gradio UI | app engineer | T1 | complete | 39 tests pass; local E2E PASS on real weights; same-part merge fix from live run |
| T5 | Price catalogue | pricing researcher (subagent) | none | complete | data/price_catalogue.csv: 215 rows, 29 sourced / 186 assumption (after review) |
| T6 | Independent review | reviewer (subagent) | T4 | complete | 1 high, 4 medium, 5 low: all fixed; 17 catalogue rows downgraded |
| T7 | HF model repo + Space | deploy | T3 | complete | weights uploaded, checksums verified; Space RUNNING on cpu-basic |
| T8 | GitHub repo + CI | deploy | T4, T7 | complete | CI run 49926941111 green: lint, test, model-smoke, deploy-hf |
| T9 | Live verify + tag v1.0.0 | deploy | T7, T8 | complete | live E2E PASS (unseen TQVCD front-breakage photo + CC0 photo); blurry photo rejected live; Space runs commit 66d1033 |

## Decisions
- 2026-12-17: damage data = CarDD Kaggle mirror `issamjebnouni/cardd`. The owner accepted the risk after being shown the official terms (prior consent, no redistribution).
- 2026-12-17: HF account = abhishek-1-gglacc.
- 2026-12-17: the Space reuses the owner's broken `glaucoscan` Space, renamed to `autoclaim-ai` and kept on cpu-basic. New Gradio CPU Spaces return 402 on free accounts, and both free ZeroGPU slots are in use. Owner approved.
- Parts: the CC0 Humans in the Loop set was found, so a YOLO11n-seg parts model is trained; the dropdown remains as an override.
- No vehicle ID exists in either dataset, so there is no split by vehicle (official CarDD split; seeded random split for parts).
- Blueprint docx was absent from the folder; the v1 brief was used as the spec.
