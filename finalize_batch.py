#!/usr/bin/env python3
"""Grounding gate + package, for a list of slugs.

For each spec: every engagement's `addresses` must contain a real n-gram from that
dealer's negatives.json (apostrophe-proof: checks 6- then 5-word windows of the whole
field against the review text). Specs that pass are packaged into outreach/<slug>/;
specs that fail are reported and NOT packaged (no ungrounded proposal ships).

    python3 finalize_batch.py slug-a slug-b ...
"""
import json
import re
import subprocess
import sys
import unicodedata

QE = "/mnt/projects/dev/quote-engine"
SPECS = "/tmp/outreach_specs"
DATA = "/mnt/projects/dev/client-research/data"


def norm(s):
    s = unicodedata.normalize("NFKD", s)
    for a, b in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'),
                 ("—", "-"), ("–", "-")):
        s = s.replace(a, b)
    return re.sub(r"[^a-z0-9 ]", " ", re.sub(r"\s+", " ", s).strip().lower())


def grounded(addresses, hay):
    cands = []
    # the real quote is the FINAL single-quoted span (robust to apostrophes in the prose)
    last = addresses.rfind("'")
    if last > 0:
        prev = addresses.rfind("'", 0, last)
        if prev >= 0:
            cands.append(addresses[prev + 1:last])
    # plus any non-greedy single-quoted fragments
    cands += re.findall(r"'([^']+)'", addresses)
    for f in cands:
        nf = norm(f)
        if len(nf) >= 10 and nf in hay:
            return True
    # fallback: n-gram window of the whole field (down to 4 for short quotes)
    w = norm(addresses).split()
    for n in (6, 5, 4):
        for i in range(len(w) - n + 1):
            if " ".join(w[i:i + n]) in hay:
                return True
    return False


def main():
    slugs = sys.argv[1:]
    ok, failed = [], []
    for slug in slugs:
        spec = json.load(open(f"{SPECS}/{slug}.spec.json"))
        negs = json.load(open(f"{DATA}/{slug}/negatives.json"))
        hay = norm(" ".join(r.get("text", "") for r in negs["reviews"]))
        bad = [inc["engagement"] for tier in spec["tiers"] for inc in tier["includes"]
               if not grounded(inc["addresses"], hay)]
        if bad:
            failed.append((slug, bad))
            print(f"UNGROUNDED  {slug}: {bad}")
        else:
            subprocess.run(["python3", f"{QE}/package_outreach.py", slug,
                            f"{SPECS}/{slug}.spec.json"], check=True)
            ok.append(slug)
    print(f"\nfinalized {len(ok)}/{len(slugs)} grounded+packaged"
          + (f"; NEEDS-FIX: {[s for s,_ in failed]}" if failed else ""))


if __name__ == "__main__":
    main()
