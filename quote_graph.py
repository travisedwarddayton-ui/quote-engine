"""quote-engine — operations video → engagement quote.

A LangGraph that turns video of a company's physical operations into a SELLABLE
quote-item list: ffmpeg extracts frames locally, a LOCAL vision model (Qwen2.5-VL
on vLLM :8001) describes what's actually happening on the floor, and the model
synthesizes concrete, grounded engagement line-items a consultant could quote.

No simulation: real frames, real local VLM, and every quote item must cite the
observed activity it rests on (the prompt forbids inventing operations not seen).
General machine — set QUOTE_COMPANY / QUOTE_INDUSTRY for any client; validated
first on "Brook", a cigar manufacturer.

    QUOTE_INPUT=data/brook QUOTE_COMPANY=Brook QUOTE_INDUSTRY="cigar manufacturer" \
        python run.py
"""
from __future__ import annotations

import base64
import glob
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from operator import add
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

HERE = os.path.dirname(os.path.abspath(__file__))

VLM_BASE_URL = os.environ.get("VLM_BASE_URL", "http://127.0.0.1:8001/v1")
VLM_MODEL = os.environ.get("VLM_MODEL", "qwen2.5-vl-7b")
VLM_API_KEY = os.environ.get("VLM_API_KEY", "sk-local")
FPS = float(os.environ.get("QUOTE_FPS", "1"))
WORKERS = int(os.environ.get("QUOTE_WORKERS", "12"))
COMPANY = os.environ.get("QUOTE_COMPANY", "the company")
INDUSTRY = os.environ.get("QUOTE_INDUSTRY", "")


def _keep(a, b):
    return b if b is not None else a


class QuoteState(TypedDict, total=False):
    input_path: Annotated[str, _keep]          # dir of videos or a single file
    videos: Annotated[list, _keep]
    frames: Annotated[list, _keep]
    frame_analyses: Annotated[list, add]       # per-frame VLM observations
    corrections: Annotated[list, _keep]        # context-verification audit log
    quote: Annotated[dict, _keep]              # {summary, items[]}
    artifacts: Annotated[dict, _keep]          # written file paths


# ── ❶ ingest ────────────────────────────────────────────────────────────────
def ingest(state: QuoteState) -> dict:
    p = state.get("input_path") or os.environ.get("QUOTE_INPUT") or "data/brook"
    p = p if os.path.isabs(p) else os.path.join(HERE, p)
    if os.path.isdir(p):
        vids = sorted(glob.glob(os.path.join(p, "*.mp4")) + glob.glob(os.path.join(p, "*.mov")))
    elif os.path.isfile(p):
        vids = [p]
    else:
        vids = []
    # drop macOS resource-fork files (._name)
    vids = [v for v in vids if not os.path.basename(v).startswith("._")]
    return {"input_path": p, "videos": vids}


# ── ❷ extract frames (ffmpeg, local) ─────────────────────────────────────────
def extract_frames(state: QuoteState) -> dict:
    fdir = os.path.join(HERE, "frames")
    os.makedirs(fdir, exist_ok=True)
    for old in glob.glob(os.path.join(fdir, "*.jpg")):
        os.remove(old)
    frames = []
    for i, v in enumerate(state.get("videos", [])):
        stem = f"v{i:02d}"
        out = os.path.join(fdir, f"{stem}_%04d.jpg")
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-i", v, "-vf", f"fps={FPS}", "-qscale:v", "3", out], check=False)
        frames.extend(sorted(glob.glob(os.path.join(fdir, f"{stem}_*.jpg"))))
    print(f"  extracted {len(frames)} frames from {len(state.get('videos', []))} videos", flush=True)
    return {"frames": frames}


# ── ❸ analyse frames (local vision model) ────────────────────────────────────
def _ctx() -> str:
    return (f"This is a frame from a video of {COMPANY}"
            + (f", a {INDUSTRY}," if INDUSTRY else "") + "'s operations / facility. ")


def _frame_prompt() -> str:
    # Context-primed: the model interprets the frame KNOWING the industry, so e.g.
    # in a cigar factory it reads brown sheet material as tobacco leaf, not leather.
    # Issue-focused: the quote rests on PROBLEMS, so the model must actively look
    # for them — manual/repetitive work, hand-counting, no visible tracking or
    # automation — and report what it actually sees (grounded, not invented).
    return (_ctx() + "Interpret everything IN THAT INDUSTRY CONTEXT. Describe ONLY "
            "what is visibly happening — do not guess beyond the image.\n"
            "Then look HARD for OPERATIONAL ISSUES a system could fix. In a frame like "
            "this, issues usually include: work done by hand that a machine could do, "
            "repetitive sorting/inspection/packing, manual counting, quality-checking "
            "by eye, no visible barcodes/scanners/sensors/screens (i.e. nothing tracked "
            "or measured), product handled loose, idle waiting. Report ONLY issues that "
            "the image actually supports — if a frame genuinely shows none, use []. "
            "For each issue, name the concrete thing you see (not a generic label).\n"
            "STRICT JSON: {\"scene\":\"<one line>\",\"activity\":\"<the task/process "
            "being performed>\",\"equipment\":[\"<machines/tools>\"],\"materials\":"
            "[\"<materials/products, named for THIS industry>\"],\"manual_steps\":"
            "[\"<manual, repetitive or labour-intensive steps>\"],\"issues\":"
            "[\"<specific observed problem a system could measure, track, count or "
            "automate — grounded in what is visible>\"]}.")


def _vlm_image(frame: str, prompt: str, max_tokens: int = 420) -> str:
    from openai import OpenAI
    client = OpenAI(base_url=VLM_BASE_URL, api_key=VLM_API_KEY, timeout=120.0)
    with open(frame, "rb") as fh:
        b64 = base64.b64encode(fh.read()).decode()
    resp = client.chat.completions.create(
        model=VLM_MODEL, temperature=0, max_tokens=max_tokens,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}])
    return resp.choices[0].message.content or ""


def _parse(txt: str) -> dict:
    m = re.search(r"\{.*\}", txt or "", re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return {}
    return {}


def _describe(frame: str) -> dict:
    p = _parse(_vlm_image(frame, _frame_prompt()))
    p["frame"] = os.path.basename(frame)
    return p


def analyze_frames(state: QuoteState) -> dict:
    frames = state.get("frames", [])
    out = [None] * len(frames)

    def one(pair):
        i, f = pair
        try:
            return i, _describe(f)
        except Exception as e:
            return i, {"frame": os.path.basename(f), "error": str(e)[:120]}

    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for i, rec in ex.map(one, enumerate(frames)):
            out[i] = rec
            done += 1
            if done % 20 == 0 or done == len(frames):
                print(f"  analysed {done}/{len(frames)} frames", flush=True)
    return {"frame_analyses": out}


# ── ❸b verify observations against industry context (re-vision flagged terms) ─
def verify_observations(state: QuoteState) -> dict:
    """Context-aware sanity check: flag observed materials/equipment that are
    implausible for the industry (e.g. 'leather' in a cigar factory), then
    RE-LOOK at an actual frame to confirm or correct — grounded in pixels, not a
    text guess. Returns a corrections audit log; corrections are applied at
    synthesis. Conservative: only clear industry mismatches are touched."""
    if not INDUSTRY:
        return {"corrections": []}
    term_frames: dict = {}
    for a in state.get("frame_analyses", []) or []:
        for key in ("materials", "equipment"):
            for t in a.get(key, []) or []:
                term_frames.setdefault(str(t).strip(), []).append(a.get("frame"))
    terms = sorted(term_frames)
    if not terms:
        return {"corrections": []}
    try:
        from openai import OpenAI
        client = OpenAI(base_url=VLM_BASE_URL, api_key=VLM_API_KEY, timeout=90.0)
        flag_prompt = (
            f"This footage is from {COMPANY}, a {INDUSTRY}. A vision model extracted "
            "these material/equipment terms from the frames. Flag ONLY terms that are "
            f"implausible or a likely misread for a {INDUSTRY}, and say what each is most "
            "likely actually. Be conservative — flag only clear industry mismatches, not "
            "plausible items. STRICT JSON: {\"flags\":[{\"term\":\"\",\"likely\":\"\","
            "\"reason\":\"\"}]}.\n\nTERMS:\n- " + "\n- ".join(terms))
        flags = (_parse(client.chat.completions.create(
            model=VLM_MODEL, temperature=0, max_tokens=600,
            messages=[{"role": "user", "content": flag_prompt}]).choices[0].message.content)
            .get("flags") or [])
    except Exception as e:
        return {"corrections": [{"error": str(e)[:120]}]}

    corrections = []
    for fl in flags[:8]:
        term = (fl.get("term") or "").strip()
        frames = term_frames.get(term) or []
        if not term or not frames:
            continue
        fr = os.path.join(HERE, "frames", frames[0])
        verdict = ""
        if os.path.isfile(fr):
            try:
                verdict = _vlm_image(fr, _ctx() + f"An automated pass labelled an object/"
                                     f"material in this frame as '{term}'. Look carefully. "
                                     "In 1-3 words, what is it ACTUALLY? Reply with just the "
                                     f"corrected term, or confirm '{term}' if correct.",
                                     max_tokens=24).strip().strip('".')
            except Exception:
                verdict = ""
        corrections.append({"term": term, "context_guess": fl.get("likely"),
                            "reason": fl.get("reason"),
                            "reverified": verdict, "frame": frames[0],
                            "applied": bool(verdict) and verdict.lower() != term.lower()})
    return {"corrections": corrections}


def _correction_map(state: QuoteState) -> dict:
    """term(lower) -> corrected term, for applied re-verified corrections."""
    return {c["term"].lower(): c["reverified"] for c in (state.get("corrections") or [])
            if c.get("applied") and c.get("reverified")}


# ── ❹ synthesize quote (Goldilocks good/better/best, grounded in observed issues) ─
# Three escalating tiers so the buyer self-selects the MIDDLE one (the target):
#   T1 entry / focused quick-win  ·  T2 RECOMMENDED core value  ·  T3 full transform.
# Pricing is a ladder (env-configurable) anchored to the productized-audit price —
# the model NEVER invents dollar figures; it only scopes. Prices are applied in code
# and flagged as proposed, so a human signs off the numbers.
TIER_PRICES = [int(x) for x in os.environ.get("QUOTE_TIER_PRICES", "15000,40000,85000").split(",")]
TIER_LABELS = os.environ.get("QUOTE_TIER_LABELS", "Essential,Recommended,Transformation").split(",")
CURRENCY = os.environ.get("QUOTE_CURRENCY", "$")
RECOMMENDED_TIER = int(os.environ.get("QUOTE_RECOMMENDED_TIER", "2"))   # 1-indexed; middle by default

QUOTE_BODY = (
    " From the OBSERVED OPERATIONS below (extracted from real video of their facility), "
    "build a THREE-TIER engagement proposal (a 'good / better / best' ladder) the client "
    "chooses from. The three tiers ESCALATE in scope:\n"
    "  Tier 1 — a focused entry engagement: the single highest-value quick win.\n"
    "  Tier 2 — the RECOMMENDED package: the core engagements that fix their biggest "
    "observed problems (this is the one most clients should pick).\n"
    "  Tier 3 — full transformation: tier 2 plus the remaining automation / analytics / "
    "integration that completes the operation.\n"
    "HARD RULES: every engagement is a SPECIFIC buildable thing (computer-vision quality/"
    "defect inspection, production-throughput counting, inventory/material tracking, "
    "automation of a manual step, floor analytics, systems integration) and each one's "
    "'addresses' field MUST name an ACTUALLY OBSERVED issue or activity from the evidence. "
    "Do NOT invent operations that were not observed. Tier 3 should be a superset of tier 2, "
    "and tier 2 a superset of tier 1's intent. Do NOT output any prices or numbers — scope "
    "only. Categories: vision-system, automation, tracking, analytics, integration.\n"
    "STRICT JSON: {\"summary\":\"<2-3 sentence read of how their operation actually runs and "
    "where it loses time/quality>\",\"tiers\":[{\"name\":\"<short package name>\",\"tagline\":"
    "\"<one-line positioning>\",\"includes\":[{\"engagement\":\"<imperative name>\",\"category\":"
    "\"\",\"addresses\":\"<the specific observed issue/activity it fixes>\",\"effort\":\"S|M|L\"}],"
    "\"outcome\":\"<the business result bought at this tier>\",\"timeline\":\"<rough delivery "
    "window>\"}]}. Exactly 3 tiers, in escalating order.")


def _money(n: int) -> str:
    return f"{CURRENCY}{n:,}"


def synthesize_quote(state: QuoteState) -> dict:
    # bundle distinct observations as grounded evidence
    cmap = _correction_map(state)   # apply context-verified corrections to terms

    def fix(t):
        return cmap.get(str(t).strip().lower(), str(t).strip())

    acts, equip, manual, issues = set(), set(), set(), set()
    for a in state.get("frame_analyses", []) or []:
        if a.get("activity"):
            acts.add(fix(a["activity"]))
        for e in a.get("equipment", []) or []:
            equip.add(fix(e))
        for m in a.get("manual_steps", []) or []:
            manual.add(fix(m))
        for x in a.get("issues", []) or []:
            issues.add(fix(x))
    evidence = (
        "ACTIVITIES OBSERVED:\n- " + "\n- ".join(sorted(acts)[:25]) +
        "\n\nEQUIPMENT/TOOLS:\n- " + "\n- ".join(sorted(equip)[:25]) +
        "\n\nMANUAL STEPS:\n- " + "\n- ".join(sorted(manual)[:25]) +
        "\n\nISSUES OBSERVED:\n- " + "\n- ".join(sorted(issues)[:25]))
    if not (acts or equip or manual or issues):
        return {"quote": {"summary": "No operations could be observed in the footage.",
                          "tiers": []}}
    from openai import OpenAI
    client = OpenAI(base_url=VLM_BASE_URL, api_key=VLM_API_KEY, timeout=120.0)
    intro = (f"You are an AI/automation consultant preparing a QUOTE for {COMPANY}"
             + (f", a {INDUSTRY}," if INDUSTRY else "") + ".")
    sys = intro + QUOTE_BODY
    resp = client.chat.completions.create(
        model=VLM_MODEL, temperature=0.2, max_tokens=2200,
        messages=[{"role": "user", "content": sys + "\n\nOBSERVED OPERATIONS:\n" + evidence}])
    q = _parse(resp.choices[0].message.content)
    tiers = q.get("tiers") if isinstance(q.get("tiers"), list) else []
    # attach the pricing ladder in code (the model never sets prices) + mark the target
    for i, t in enumerate(tiers[:3]):
        t["price"] = TIER_PRICES[i] if i < len(TIER_PRICES) else None
        t["price_display"] = _money(t["price"]) if t.get("price") is not None else "—"
        if not t.get("name") and i < len(TIER_LABELS):
            t["name"] = TIER_LABELS[i].strip()
        t["recommended"] = (i + 1 == RECOMMENDED_TIER)
    return {"quote": {"summary": q.get("summary", ""), "tiers": tiers[:3],
                      "pricing_note": "Proposed anchors — adjust QUOTE_TIER_PRICES to set final figures."}}


# ── ❺ emit quote (artifacts are node outputs) ────────────────────────────────
def _aggregate_findings(state: QuoteState) -> dict:
    """Roll per-frame observations into grounded findings with frame-frequency.
    Frequency (how many of the N frames show a thing) is the prioritization
    signal — a process seen in 30 frames is a stronger build target than one
    seen once. Context-verified corrections are applied so terms read true to
    the industry. This is the raw evidence the quote rests on."""
    cmap = _correction_map(state)

    def fix(t):
        return cmap.get(str(t).strip().lower(), str(t).strip())

    buckets = {"activities": {}, "equipment": {}, "manual_steps": {}, "issues": {}}
    key_map = {"activity": "activities", "equipment": "equipment",
               "manual_steps": "manual_steps", "issues": "issues"}
    for a in state.get("frame_analyses", []) or []:
        frame = a.get("frame")
        vals = {"activity": [a["activity"]] if a.get("activity") else []}
        vals.update({k: (a.get(k) or []) for k in ("equipment", "manual_steps", "issues")})
        for src, bucket in key_map.items():
            for v in vals[src]:
                term = fix(v)
                if not term:
                    continue
                rec = buckets[bucket].setdefault(term, {"term": term, "frames": []})
                if frame and frame not in rec["frames"]:
                    rec["frames"].append(frame)
    out = {}
    for bucket, items in buckets.items():
        rows = [{"term": r["term"], "count": len(r["frames"]),
                 "frames": sorted(r["frames"])[:8]} for r in items.values()]
        out[bucket] = sorted(rows, key=lambda r: (-r["count"], r["term"]))
    return out


def emit_quote(state: QuoteState) -> dict:
    q = state.get("quote") or {}
    out_dir = os.path.join(HERE, "out")
    os.makedirs(out_dir, exist_ok=True)
    # findings — the grounded observations the quote rests on (frame-frequency = signal)
    findings = _aggregate_findings(state)
    fpath = os.path.join(out_dir, "findings.json")
    with open(fpath, "w") as f:
        json.dump({"company": COMPANY, "industry": INDUSTRY,
                   "frames_analysed": len(state.get("frame_analyses", []) or []),
                   "context_corrections": state.get("corrections", []),
                   **findings}, f, indent=2)
    fmpath = os.path.join(out_dir, "findings.md")
    flines = [f"# Observations — {COMPANY}" + (f" ({INDUSTRY})" if INDUSTRY else ""),
              f"_Grounded in {len(state.get('frame_analyses', []) or [])} frames of real "
              f"facility footage. Count = frames in which the model saw it._", ""]
    titles = {"activities": "Activities observed", "equipment": "Equipment / tools",
              "manual_steps": "Manual / labour-intensive steps",
              "issues": "Issues observed (automation / tracking opportunities)"}
    for bucket, title in titles.items():
        flines.append(f"## {title}")
        for r in findings[bucket][:25]:
            flines.append(f"- **{r['term']}**  ·  {r['count']} frame(s)")
        flines.append("")
    with open(fmpath, "w") as f:
        f.write("\n".join(flines))
    print(f"  wrote {fpath} and {fmpath}", flush=True)
    jpath = os.path.join(out_dir, "quote.json")
    with open(jpath, "w") as f:
        json.dump({"company": COMPANY, "industry": INDUSTRY,
                   "frames_analysed": len(state.get("frame_analyses", []) or []),
                   "context_corrections": state.get("corrections", []),
                   **q}, f, indent=2)
    mpath = os.path.join(out_dir, "quote.md")
    tiers = q.get("tiers", []) or []
    lines = [f"# Engagement proposal — {COMPANY}" + (f" ({INDUSTRY})" if INDUSTRY else ""), ""]
    if q.get("summary"):
        lines += [f"_{q['summary']}_", ""]
    # at-a-glance ladder
    lines += ["## Options at a glance", "",
              "| Tier | Package | Investment | |",
              "|---|---|---|---|"]
    for i, t in enumerate(tiers, 1):
        star = " ⭐ **recommended**" if t.get("recommended") else ""
        lines.append(f"| {i} | **{t.get('name','')}** — {t.get('tagline','')} "
                     f"| {t.get('price_display','—')} |{star} |")
    lines.append("")
    # full tier detail
    for i, t in enumerate(tiers, 1):
        tag = "  ⭐ RECOMMENDED" if t.get("recommended") else ""
        lines += [f"## Tier {i} — {t.get('name','')}  ·  {t.get('price_display','—')}{tag}",
                  f"_{t.get('tagline','')}_", ""]
        for inc in t.get("includes", []) or []:
            lines.append(f"- **{inc.get('engagement','')}**  ·  [{inc.get('category','')}] · "
                         f"effort {inc.get('effort','')}  \n"
                         f"  Fixes (observed): {inc.get('addresses','')}")
        lines += ["",
                  f"**Outcome:** {t.get('outcome','')}",
                  f"**Timeline:** {t.get('timeline','')}", ""]
    if q.get("pricing_note"):
        lines += ["---", f"_Pricing: {q['pricing_note']}_", ""]
    with open(mpath, "w") as f:
        f.write("\n".join(lines))
    print(f"  wrote {jpath} and {mpath} ({len(tiers)} tiers)", flush=True)
    return {"artifacts": {"json": jpath, "md": mpath,
                          "findings_json": fpath, "findings_md": fmpath}}


# ── ❻ emit PDF (brand-styled deliverable; node, not a side script) ────────────
def emit_pdf(state: QuoteState) -> dict:
    """Render the quote into a professional RealTimeData.ai-branded PDF.
    The render helper builds the HTML; weasyprint produces the PDF. This is a
    graph node so the client-facing deliverable is a first-class output."""
    import datetime
    import pdf_render

    q = state.get("quote") or {}
    if not (q.get("tiers")):
        print("  emit_pdf: no tiers in quote — skipping PDF", flush=True)
        return {}
    out_dir = os.path.join(HERE, "out")
    os.makedirs(out_dir, exist_ok=True)
    frames = len(state.get("frame_analyses", []) or []) or None
    date = os.environ.get("QUOTE_DATE") or datetime.date.today().strftime("%d %B %Y")
    grounding = os.environ.get("QUOTE_GROUNDING") or None
    html = pdf_render.build_html(q, COMPANY, INDUSTRY, date, frames, grounding)
    stem = os.environ.get("QUOTE_OUT_STEM", "quote")   # per-client output without clobbering
    hpath = os.path.join(out_dir, f"{stem}.html")
    with open(hpath, "w") as f:
        f.write(html)
    ppath = os.path.join(out_dir, f"{stem}.pdf")
    weasy = os.environ.get("WEASYPRINT", "weasyprint")
    r = subprocess.run([weasy, hpath, ppath], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.isfile(ppath):
        print(f"  emit_pdf: weasyprint failed: {r.stderr[:300]}", flush=True)
        return {"artifacts": {**(state.get("artifacts") or {}), "html": hpath}}
    print(f"  wrote {ppath} ({os.path.getsize(ppath)//1024} KB)", flush=True)
    return {"artifacts": {**(state.get("artifacts") or {}), "html": hpath, "pdf": ppath}}


def build_graph():
    g = StateGraph(QuoteState)
    g.add_node("ingest", ingest)
    g.add_node("extract_frames", extract_frames)
    g.add_node("analyze_frames", analyze_frames)
    g.add_node("verify_observations", verify_observations)
    g.add_node("synthesize_quote", synthesize_quote)
    g.add_node("emit_quote", emit_quote)
    g.add_node("emit_pdf", emit_pdf)
    g.add_edge(START, "ingest")
    g.add_edge("ingest", "extract_frames")
    g.add_edge("extract_frames", "analyze_frames")
    g.add_edge("analyze_frames", "verify_observations")
    g.add_edge("verify_observations", "synthesize_quote")
    g.add_edge("synthesize_quote", "emit_quote")
    g.add_edge("emit_quote", "emit_pdf")
    g.add_edge("emit_pdf", END)
    return g.compile()


graph = build_graph()
