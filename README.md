# quote-engine

Turn video of a company's **physical operations** into a **sellable engagement
quote**. A LangGraph pipeline:

```
ingest → extract_frames (ffmpeg, local) → analyze_frames (local Qwen2.5-VL)
       → synthesize_quote (grounded LLM) → emit_quote (quote.json + quote.md)
```

- **Local, no cloud**: ffmpeg extracts frames; a local vision model (Qwen2.5-VL
  on vLLM `:8001`) describes what's actually happening on the floor.
- **Grounded, no fabrication**: every quote item must cite the observed activity
  or inefficiency it rests on (`basis`); the prompt forbids inventing operations
  that weren't seen. Thin footage → fewer items.
- **General machine**: set `QUOTE_COMPANY` / `QUOTE_INDUSTRY` for any client.

## Run

```bash
# vLLM must be serving the vision model on :8001 (../framework-graph/model.sh vlm)
QUOTE_INPUT=data/brook QUOTE_COMPANY=Brook QUOTE_INDUSTRY="cigar manufacturer" \
    .venv/bin/python run.py
```

Env: `QUOTE_INPUT` (dir of videos or a file), `QUOTE_COMPANY`, `QUOTE_INDUSTRY`,
`QUOTE_FPS` (default 1), `QUOTE_WORKERS` (12), `VLM_BASE_URL`, `VLM_MODEL`.

Outputs land in `out/quote.json` and `out/quote.md`.

## Validated

First run: **Brook** (cigar manufacturer), 6 WhatsApp clips → 87 frames →
5 grounded engagements (defect-inspection vision system, inventory tracking,
throughput counting, manual-step automation, floor analytics).

## Deps

`langgraph`, `openai`; `ffmpeg`; a vLLM server for the vision model. Frames are
written to `frames/`, outputs to `out/` (both gitignored).
