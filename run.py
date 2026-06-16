#!/usr/bin/env python3
"""Run the quote-engine graph end-to-end and print the quote."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quote_graph import COMPANY, INDUSTRY, graph  # noqa: E402

state = graph.invoke({"input_path": os.environ.get("QUOTE_INPUT", "data/brook")},
                     {"recursion_limit": 50})
q = state.get("quote", {})
print("\n" + "=" * 64)
print(f"QUOTE — {COMPANY}" + (f" ({INDUSTRY})" if INDUSTRY else ""))
print("=" * 64)
print(q.get("summary", ""), "\n")
for i, it in enumerate(q.get("items", []), 1):
    print(f"{i}. {it.get('title','')}  [{it.get('category','')}] · effort {it.get('effort','')}")
    print(f"   scope  : {it.get('scope','')}")
    print(f"   outcome: {it.get('outcome','')}")
    print(f"   basis  : {it.get('basis','')}\n")
corr = [c for c in (state.get("corrections") or []) if c.get("applied")]
if corr:
    print("context corrections (re-verified against the frame):")
    for c in corr:
        print(f"   '{c['term']}' → '{c['reverified']}'  ({c.get('reason','')}) [{c['frame']}]")
print("artifacts:", state.get("artifacts"))
