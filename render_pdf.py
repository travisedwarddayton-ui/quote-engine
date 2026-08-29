#!/usr/bin/env python3
"""Re-render the PDF from the already-produced out/quote.json.

The PDF is produced by the emit_pdf graph NODE; this entrypoint just feeds it the
persisted quote so we can iterate on the deliverable without re-running the (GPU,
minutes-long) vision pass. Company/industry are read from the quote so the run is
self-contained.

    ./.venv/bin/python render_pdf.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

qpath = os.environ.get("QUOTE_JSON") or os.path.join(HERE, "out", "quote.json")
with open(qpath) as f:
    data = json.load(f)

orig_company = data.get("company") or ""
# QUOTE_ANON=1 anonymizes the deliverable: drop the client name from the title and
# scrub it out of the generated summary (data in quote.json is left untouched).
anon = os.environ.get("QUOTE_ANON", "").lower() in ("1", "true", "yes")

# prime company/industry before importing the graph (module reads them at import)
os.environ["QUOTE_COMPANY"] = "" if anon else (orig_company or "the company")
os.environ.setdefault("QUOTE_INDUSTRY", data.get("industry") or "")

import pdf_render   # noqa: E402
import quote_graph  # noqa: E402

summary = data.get("summary") or ""
if anon:
    summary = pdf_render.scrub_company(summary, orig_company)

n = int(data.get("frames_analysed") or 0)
state = {
    "quote": {"summary": summary,
              "tiers": data.get("tiers"),
              "pricing_note": data.get("pricing_note")},
    "frame_analyses": [{}] * n,   # only the count is used (for the grounding line)
}
out = quote_graph.emit_pdf(state)
print("artifacts:", out.get("artifacts"))
