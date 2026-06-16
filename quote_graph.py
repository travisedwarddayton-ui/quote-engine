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
VLM_PROMPT = (
    "This is a frame from a video of a company's physical operations / facility. "
    "Describe ONLY what is visibly happening — do not guess beyond the image. "
    "STRICT JSON: {\"scene\":\"<one line>\",\"activity\":\"<the task/process being "
    "performed>\",\"equipment\":[\"<machines/tools>\"],\"materials\":[\"<materials/"
    "products>\"],\"manual_steps\":[\"<manual, repetitive or labour-intensive steps>\"],"
    "\"inefficiencies\":[\"<bottlenecks, manual counting/tracking, anything a system "
    "could measure or automate>\"]}. Empty list where nothing is visible.")


def _parse(txt: str) -> dict:
    m = re.search(r"\{.*\}", txt or "", re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return {}
    return {}


def _describe(frame: str) -> dict:
    from openai import OpenAI
    client = OpenAI(base_url=VLM_BASE_URL, api_key=VLM_API_KEY, timeout=120.0)
    with open(frame, "rb") as fh:
        b64 = base64.b64encode(fh.read()).decode()
    resp = client.chat.completions.create(
        model=VLM_MODEL, temperature=0, max_tokens=420,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": VLM_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}])
    p = _parse(resp.choices[0].message.content)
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


# ── ❹ synthesize quote (grounded engagement line-items) ──────────────────────
QUOTE_BODY = (
    " From the OBSERVED OPERATIONS below (extracted from real video of "
    "their facility), produce a quote-item list: concrete engagements you could sell. "
    "HARD RULES: each item is a SPECIFIC buildable engagement (e.g. computer-vision "
    "quality/defect inspection, production-throughput counting, inventory/material "
    "tracking, automation of a manual step, floor analytics) tied to an ACTUALLY "
    "OBSERVED activity or inefficiency — name it in 'basis'. Do NOT invent operations "
    "that were not observed. If observations are thin, return fewer items. Give an "
    "effort tier (S/M/L) and the client OUTCOME (what they're buying). Categories: "
    "vision-system, automation, tracking, analytics, integration. Return 3-6 items, "
    "highest-value first. STRICT JSON: {\"summary\":\"<2-3 sentence read of how their "
    "operation actually runs>\",\"items\":[{\"title\":\"<imperative engagement name>\","
    "\"category\":\"\",\"effort\":\"S|M|L\",\"scope\":\"<what you build/deliver>\","
    "\"outcome\":\"<client value>\",\"basis\":\"<the observed activity/inefficiency>\"}]}")


def synthesize_quote(state: QuoteState) -> dict:
    # bundle distinct observations as grounded evidence
    acts, equip, manual, ineff = set(), set(), set(), set()
    for a in state.get("frame_analyses", []) or []:
        if a.get("activity"):
            acts.add(a["activity"].strip())
        for e in a.get("equipment", []) or []:
            equip.add(str(e).strip())
        for m in a.get("manual_steps", []) or []:
            manual.add(str(m).strip())
        for x in a.get("inefficiencies", []) or []:
            ineff.add(str(x).strip())
    evidence = (
        "ACTIVITIES OBSERVED:\n- " + "\n- ".join(sorted(acts)[:25]) +
        "\n\nEQUIPMENT/TOOLS:\n- " + "\n- ".join(sorted(equip)[:25]) +
        "\n\nMANUAL STEPS:\n- " + "\n- ".join(sorted(manual)[:25]) +
        "\n\nINEFFICIENCIES:\n- " + "\n- ".join(sorted(ineff)[:25]))
    if not (acts or equip or manual or ineff):
        return {"quote": {"summary": "No operations could be observed in the footage.",
                          "items": []}}
    from openai import OpenAI
    client = OpenAI(base_url=VLM_BASE_URL, api_key=VLM_API_KEY, timeout=120.0)
    intro = (f"You are an AI/automation consultant preparing a QUOTE for {COMPANY}"
             + (f", a {INDUSTRY}," if INDUSTRY else "") + ".")
    sys = intro + QUOTE_BODY
    resp = client.chat.completions.create(
        model=VLM_MODEL, temperature=0.2, max_tokens=1700,
        messages=[{"role": "user", "content": sys + "\n\nOBSERVED OPERATIONS:\n" + evidence}])
    q = _parse(resp.choices[0].message.content)
    if not isinstance(q.get("items"), list):
        q = {"summary": q.get("summary", ""), "items": []}
    return {"quote": q}


# ── ❺ emit quote (artifacts are node outputs) ────────────────────────────────
def emit_quote(state: QuoteState) -> dict:
    q = state.get("quote") or {}
    out_dir = os.path.join(HERE, "out")
    os.makedirs(out_dir, exist_ok=True)
    jpath = os.path.join(out_dir, "quote.json")
    with open(jpath, "w") as f:
        json.dump({"company": COMPANY, "industry": INDUSTRY,
                   "frames_analysed": len(state.get("frame_analyses", []) or []),
                   **q}, f, indent=2)
    mpath = os.path.join(out_dir, "quote.md")
    lines = [f"# Engagement quote — {COMPANY}" + (f" ({INDUSTRY})" if INDUSTRY else ""), ""]
    if q.get("summary"):
        lines += [f"_{q['summary']}_", ""]
    for i, it in enumerate(q.get("items", []), 1):
        lines += [f"## {i}. {it.get('title','')}  ·  [{it.get('category','')}] · effort {it.get('effort','')}",
                  f"**Scope:** {it.get('scope','')}",
                  f"**Outcome:** {it.get('outcome','')}",
                  f"**Basis (observed):** {it.get('basis','')}", ""]
    with open(mpath, "w") as f:
        f.write("\n".join(lines))
    print(f"  wrote {jpath} and {mpath} ({len(q.get('items', []))} items)", flush=True)
    return {"artifacts": {"json": jpath, "md": mpath}}


def build_graph():
    g = StateGraph(QuoteState)
    g.add_node("ingest", ingest)
    g.add_node("extract_frames", extract_frames)
    g.add_node("analyze_frames", analyze_frames)
    g.add_node("synthesize_quote", synthesize_quote)
    g.add_node("emit_quote", emit_quote)
    g.add_edge(START, "ingest")
    g.add_edge("ingest", "extract_frames")
    g.add_edge("extract_frames", "analyze_frames")
    g.add_edge("analyze_frames", "synthesize_quote")
    g.add_edge("synthesize_quote", "emit_quote")
    g.add_edge("emit_quote", END)
    return g.compile()


graph = build_graph()
