"""Render a grounded engagement quote into a professional, brand-styled PDF.

Pure render helper — no graph state, no LLM. Takes the quote dict the graph
produced and returns HTML; the emit_pdf NODE calls build_html() then weasyprint.
RealTimeData.ai minimal-luxe brand: deep ocean + cream, single gold accent,
Montserrat + Cormorant Garamond. Goldilocks layout: three escalating tiers as
columns with the recommended (middle) tier visually anchored.
"""
from __future__ import annotations

import base64
import html
import os

# ── brand kit (RealTimeData.ai — see memory: realtimedata-brand / travis-contact) ─
OCEAN = "#0E2A38"
GOLD = "#C8AF85"
CREAM = "#F6F2EE"
SAGE = "#A6B199"
INK = "#1c2b33"
MUTE = "#5d6b72"

BRAND_DIR = "/mnt/projects/dev/video-creation/brand/assets"
LOGO_CREAM = os.path.join(BRAND_DIR, "rtd-logo-cream-transparent.png")   # on ocean
LOGO_OCEAN = os.path.join(BRAND_DIR, "rtd-logo-ocean-transparent.png")   # on cream

CONTACT = {
    "name": "Travis Dayton",
    "web": "realtimedata.ai",
    "phone": "+34 695 651 093",
    "linkedin": "linkedin.com/in/travisdayton",
}

CAT_LABEL = {
    "vision-system": "Computer Vision",
    "automation": "Automation",
    "tracking": "Tracking",
    "analytics": "Analytics",
    "integration": "Integration",
}


def _b64(path: str) -> str:
    try:
        with open(path, "rb") as fh:
            return "data:image/png;base64," + base64.b64encode(fh.read()).decode()
    except Exception:
        return ""


def _esc(s) -> str:
    return html.escape(str(s or ""))


def scrub_company(text: str, company: str) -> str:
    """Remove a client name from generated prose so the PDF can be anonymized,
    while keeping it readable. General — works for any company string."""
    if not text or not company:
        return text or ""
    out = text
    for apos in ("'s", "’s"):                     # "Brook's" -> "The"
        out = out.replace(company + apos, "The")
    out = out.replace(company, "the operation")          # bare "Brook" -> "the operation"
    return out


def _tier_card(t: dict, idx: int) -> str:
    rec = bool(t.get("recommended"))
    badge = '<div class="ribbon">RECOMMENDED</div>' if rec else ""
    builds = (f'<div class="builds">Everything in {_esc(t.get("builds_on"))}, plus:</div>'
              if t.get("builds_on") else "")
    includes = []
    for inc in t.get("includes", []) or []:
        cat = CAT_LABEL.get(inc.get("category", ""), (inc.get("category") or "").title())
        eff = _esc(inc.get("effort", ""))
        includes.append(
            f'<li><div class="eng">{_esc(inc.get("engagement"))}'
            f'<span class="cat">{_esc(cat)} · {eff}</span></div>'
            f'<div class="addr">Fixes (observed): {_esc(inc.get("addresses"))}</div></li>')
    inc_html = "\n".join(includes)
    return f"""
    <div class="card {'rec' if rec else ''}">
      {badge}
      <div class="card-head">
        <div class="tier-no">Tier {idx}</div>
        <div class="tier-name">{_esc(t.get('name'))}</div>
        <div class="tier-tag">{_esc(t.get('tagline'))}</div>
        <div class="price">{_esc(t.get('price_display'))}</div>
      </div>
      {builds}
      <ul class="includes">{inc_html}</ul>
      <div class="card-foot">
        <div class="outcome"><span>Outcome</span>{_esc(t.get('outcome'))}</div>
        <div class="timeline"><span>Timeline</span>{_esc(t.get('timeline'))}</div>
      </div>
    </div>"""


def build_html(quote: dict, company: str, industry: str, date: str,
               frames: int | None = None, grounding: str | None = None) -> str:
    tiers = quote.get("tiers", []) or []
    cards = "\n".join(_tier_card(t, i + 1) for i, t in enumerate(tiers))
    if company:
        sub = f"{_esc(company)}" + (f" — {_esc(industry)}" if industry else "")
    else:   # anonymized: keep the industry context, drop the client name
        sub = f"a {_esc(industry)}" if industry else "your operation"
    # grounding line is modality-agnostic: video frames, customer reviews, etc.
    if grounding:
        grounding = _esc(grounding)
    elif frames:
        grounding = f"Grounded in {frames} frames of on-site operations footage."
    else:
        grounding = "Grounded in on-site operations footage."
    note = _esc(quote.get("pricing_note", ""))
    # text wordmark renders crisper than the thin-stroke logo PNG on the dark band
    logo_img = '<div class="logo-txt">RealTimeData<span>.ai</span></div>'

    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
@page {{
  size: A4;
  margin: 0;
}}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; background: {CREAM}; color: {INK};
  font-family: 'Montserrat', sans-serif; -webkit-font-smoothing: antialiased; }}
.page {{ padding: 0; }}

/* header band */
.masthead {{ background: {OCEAN}; color: {CREAM}; padding: 9mm 16mm 6mm 16mm;
  display: flex; justify-content: space-between; align-items: flex-start; }}
.logo-txt {{ font-weight: 200; letter-spacing: 3px; font-size: 18px; color: {CREAM}; }}
.logo-txt span {{ color: {GOLD}; }}
.mast-right {{ text-align: right; font-weight: 200; letter-spacing: 2px;
  font-size: 9px; color: {SAGE}; text-transform: uppercase; line-height: 1.7; }}
.title-wrap {{ background: {OCEAN}; color: {CREAM}; padding: 0 16mm 8mm 16mm; }}
.eyebrow {{ color: {GOLD}; letter-spacing: 5px; font-size: 10px; font-weight: 300;
  text-transform: uppercase; }}
h1 {{ font-family: 'Cormorant Garamond', serif; font-weight: 300; font-size: 35px;
  margin: 5px 0 2px 0; letter-spacing: .5px; }}
.subtitle {{ font-weight: 300; letter-spacing: 1px; font-size: 13px; color: #cfd9dd; }}
.rule {{ height: 2px; width: 56px; background: {GOLD}; margin: 10px 0 0 0; }}

/* summary */
.summary {{ padding: 6mm 16mm 2mm 16mm; }}
.summary .lead {{ font-family: 'Cormorant Garamond', serif; font-size: 17px;
  font-style: italic; color: {INK}; line-height: 1.5; font-weight: 500; }}
.summary .ground {{ margin-top: 7px; font-size: 8.5px; letter-spacing: 1px;
  text-transform: uppercase; color: {MUTE}; }}

/* tier section */
.section-label {{ padding: 4mm 16mm 3mm 16mm; color: {OCEAN}; font-weight: 600;
  letter-spacing: 3px; font-size: 11px; text-transform: uppercase; }}
.cards {{ display: flex; gap: 5mm; padding: 0 16mm; align-items: stretch; }}
.card {{ flex: 1 1 0; width: 33%; background: #fff; border: 1px solid #e4ddd2;
  border-radius: 4px; padding: 6mm 5.5mm 5mm 5.5mm; position: relative; }}
.card.rec {{ border: 1.5px solid {GOLD}; box-shadow: 0 6px 22px rgba(14,42,56,.10); }}
.ribbon {{ position: absolute; top: -10px; left: 50%; transform: translateX(-50%);
  background: {GOLD}; color: {OCEAN}; font-size: 8px; font-weight: 700;
  letter-spacing: 2px; padding: 4px 12px; border-radius: 20px; white-space: nowrap; }}
.tier-no {{ color: {GOLD}; font-size: 9px; letter-spacing: 2px; font-weight: 600;
  text-transform: uppercase; }}
.tier-name {{ font-family: 'Cormorant Garamond', serif; font-size: 22px;
  color: {OCEAN}; font-weight: 600; margin-top: 2px; line-height: 1.1; }}
.tier-tag {{ font-size: 9.5px; color: {MUTE}; margin: 4px 0 6px; line-height: 1.35;
  min-height: 20px; }}
.price {{ font-size: 24px; font-weight: 300; color: {OCEAN}; letter-spacing: .5px; }}
.card-head {{ border-bottom: 1px solid #eee5d8; padding-bottom: 5px; }}
.builds {{ font-size: 8.5px; font-style: italic; color: {OCEAN}; margin: 9px 0 -2px;
  letter-spacing: .3px; }}
ul.includes {{ list-style: none; margin: 8px 0; padding: 0; }}
ul.includes li {{ margin-bottom: 6px; padding-left: 12px; position: relative; }}
ul.includes li:before {{ content: ""; position: absolute; left: 0; top: 5px;
  width: 5px; height: 5px; background: {GOLD}; border-radius: 50%; }}
.eng {{ font-size: 10.5px; font-weight: 600; color: {INK}; line-height: 1.25; }}
.eng .cat {{ display: block; font-weight: 400; font-size: 8px; letter-spacing: 1px;
  text-transform: uppercase; color: {SAGE}; margin-top: 1px; }}
.addr {{ font-size: 8.5px; color: {MUTE}; line-height: 1.3; margin-top: 2px;
  font-style: italic; }}
.card-foot {{ border-top: 1px solid #eee5d8; padding-top: 6px; }}
.outcome, .timeline {{ font-size: 9px; color: {INK}; line-height: 1.4; margin-top: 4px; }}
.outcome span, .timeline span {{ display: block; font-size: 7.5px; letter-spacing: 1.5px;
  text-transform: uppercase; color: {GOLD}; font-weight: 700; margin-bottom: 1px; }}

/* footer */
.note {{ padding: 4mm 16mm 0; font-size: 8.5px; color: {MUTE}; font-style: italic; }}
.footer {{ margin-top: 3mm; padding: 4.5mm 16mm; background: {OCEAN}; color: {CREAM};
  display: flex; justify-content: space-between; align-items: center; }}
.footer .who {{ font-family: 'Cormorant Garamond', serif; font-size: 16px; }}
.footer .who span {{ color: {GOLD}; }}
.footer .contact {{ text-align: right; font-size: 9px; font-weight: 300;
  letter-spacing: .5px; line-height: 1.7; color: #d7e0e3; }}
.footer .contact b {{ color: {GOLD}; font-weight: 400; }}
</style></head><body><div class="page">

  <div class="masthead">
    {logo_img}
    <div class="mast-right">Engagement Proposal<br/>{_esc(date)}<br/>Confidential</div>
  </div>
  <div class="title-wrap">
    <div class="eyebrow">AI &amp; Automation · Operations</div>
    <h1>Engagement Proposal</h1>
    <div class="subtitle">Prepared for {sub}</div>
    <div class="rule"></div>
  </div>

  <div class="summary">
    <div class="lead">{_esc(quote.get('summary'))}</div>
    <div class="ground">{grounding}</div>
  </div>

  <div class="section-label">Three ways to engage</div>
  <div class="cards">{cards}</div>

  {f'<div class="note">{note}</div>' if note else ''}

  <div class="footer">
    <div class="who">RealTimeData<span>.ai</span></div>
    <div class="contact">
      <b>{_esc(CONTACT['name'])}</b><br/>
      {_esc(CONTACT['web'])} &nbsp;·&nbsp; {_esc(CONTACT['phone'])}<br/>
      {_esc(CONTACT['linkedin'])}
    </div>
  </div>

</div></body></html>"""
