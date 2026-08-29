#!/usr/bin/env python3
"""Deterministic packaging node for the outreach pipeline.

Takes ONE proposal spec (a quote.json that also carries contact + email fields,
authored by the mining step) and emits a self-contained client folder:

    outreach/<slug>/
        <slug>_proposal.pdf            desktop A4 deliverable
        <slug>_proposal_mobile.png     800px stacked, email-inline friendly
        email.txt                      2-sentence no-oriented email + send headers

No LLM here — this is the deterministic seam. The grounded judgment (which gaps,
which real quotes, the tiers, the email line) lives upstream in the mining agent.

Run with SYSTEM python3 (needs PIL + weasyprint on PATH). pdf_render is pure-stdlib.

    python3 package_outreach.py <slug> <path/to/spec.json>
"""
import glob
import json
import os
import subprocess
import sys

QE = "/mnt/projects/dev/quote-engine"
sys.path.insert(0, QE)
import pdf_render  # noqa: E402
from PIL import Image, ImageChops  # noqa: E402

CREAM = (246, 242, 238)
MOBILE_CSS = """
/* ---- mobile stacked override (single tall column, phone width) ---- */
@page { size: 384px 5200px; margin: 0; }
.masthead { padding: 20px 18px 14px 18px; }
.title-wrap { padding: 0 18px 16px 18px; }
.summary { padding: 16px 18px 4px 18px; }
.summary .lead { font-size: 16px; }
.section-label { padding: 16px 18px 8px 18px; font-size: 12px; }
.cards { display: block; padding: 0 18px; }
.card { width: 100%; flex: none; margin-bottom: 16px; padding: 16px 16px 14px; }
.card.rec { box-shadow: none; }
.ribbon { top: -9px; }
.tier-tag { min-height: 0; font-size: 11px; }
.tier-name { font-size: 24px; }
.price { font-size: 26px; }
.eng { font-size: 12px; } .addr { font-size: 10px; }
.outcome, .timeline { font-size: 10.5px; }
.note { padding: 12px 18px 0; font-size: 10px; }
.footer { padding: 16px 18px; flex-direction: column; gap: 8px; align-items: flex-start; }
.footer .contact { text-align: left; font-size: 11px; }
h1 { font-size: 30px; }
"""


def _weasy(src_html, out_pdf):
    r = subprocess.run(["weasyprint", src_html, out_pdf], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.isfile(out_pdf):
        raise RuntimeError(f"weasyprint failed: {r.stderr[:300]}")


def main():
    slug, qpath = sys.argv[1], sys.argv[2]
    data = json.load(open(qpath))

    # contact override (default brand contact is the Spain number; US clients use USA)
    for k in ("name", "web", "phone", "linkedin"):
        if (data.get("contact") or {}).get(k):
            pdf_render.CONTACT[k] = data["contact"][k]

    quote = {"summary": data.get("summary"), "tiers": data.get("tiers"),
             "pricing_note": data.get("pricing_note")}
    if not quote["tiers"]:
        raise SystemExit(f"{slug}: no tiers in spec — refusing to package empty proposal")

    company = data.get("company") or "the company"
    industry = data.get("industry") or ""
    date = data.get("date") or "18 June 2026"
    grounding = data.get("grounding")
    frames = data.get("frames_analysed") or None

    out_dir = os.path.join(QE, "outreach", slug)
    os.makedirs(out_dir, exist_ok=True)

    html = pdf_render.build_html(quote, company, industry, date, frames, grounding)

    # desktop pdf
    dhtml = os.path.join(out_dir, "_desk.html")
    open(dhtml, "w").write(html)
    _weasy(dhtml, os.path.join(out_dir, f"{slug}_proposal.pdf"))

    # mobile png (stacked)
    mhtml = os.path.join(out_dir, "_mob.html")
    mpdf = os.path.join(out_dir, "_mob.pdf")
    open(mhtml, "w").write(html.replace("</style>", MOBILE_CSS + "\n</style>"))
    _weasy(mhtml, mpdf)
    pref = os.path.join(out_dir, "_mobpg")
    subprocess.run(["pdftoppm", "-png", "-r", "200", mpdf, pref], capture_output=True, text=True)
    pages = sorted(glob.glob(pref + "*.png"))
    ims = [Image.open(p).convert("RGB") for p in pages]
    W = ims[0].size[0]; H = sum(i.size[1] for i in ims)
    canvas = Image.new("RGB", (W, H), CREAM); y = 0
    for im in ims:
        canvas.paste(im, (0, y)); y += im.size[1]
    diff = ImageChops.difference(canvas, Image.new("RGB", canvas.size, CREAM))
    mask = diff.convert("L").point(lambda p: 255 if p > 14 else 0)  # tolerance vs AA/off-by-one
    bbox = mask.getbbox()
    bottom = (bbox[3] + 24) if bbox else H
    canvas.crop((0, 0, W, min(H, bottom))).save(
        os.path.join(out_dir, f"{slug}_proposal_mobile.png"))

    # email.txt
    em = data.get("email") or {}
    L = []
    for label, key in (("To", "to"), ("Cc", "cc"), ("Attn", "attn")):
        if em.get(key):
            L.append(f"{label}:".ljust(6) + em[key])
    if L:
        L.append("")
    if em.get("subject"):
        L += [f"Subject: {em['subject']}", ""]
    L.append((em.get("body") or "").strip())
    L += ["", f"{pdf_render.CONTACT['name']} · {pdf_render.CONTACT['web']} · {pdf_render.CONTACT['phone']}"]
    open(os.path.join(out_dir, "email.txt"), "w").write("\n".join(L) + "\n")

    # cleanup intermediates
    for p in pages + [dhtml, mhtml, mpdf]:
        try:
            os.remove(p)
        except OSError:
            pass
    print(f"packaged outreach/{slug}/  ({company})")


if __name__ == "__main__":
    main()
