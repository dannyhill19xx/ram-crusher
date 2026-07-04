"""Ingest the deep-research workflow output into research notes + SOURCES.md + VERIFICATION.md.

Reads the workflow result JSON (the pipeline's returned array of
{key, title, note:{markdown,key_claims,sources}, verify:{verdicts,overall}}),
writes one research/<key>.md per note (with its own numbered sources so inline
[n] markers resolve, plus a post-verification correction banner), a global
deduped SOURCES.md, and research/VERIFICATION.md.
"""
import json
import os
import sys

OUT_JSON = sys.argv[1] if len(sys.argv) > 1 else (
    r"C:\Users\kandr\AppData\Local\Temp\claude\e--RAM-Crusher"
    r"\a28bd421-c14e-4c68-93a9-3fb05d1a7bf0\tasks\w793w0mjp.output")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "research")
os.makedirs(RES, exist_ok=True)


def w(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def main():
    data = json.load(open(OUT_JSON, encoding="utf-8"))
    results = data["result"]
    entries = [e for e in results if e and e.get("note")]

    # ---- per-note files ----
    for e in entries:
        note, ver = e["note"], e.get("verify") or {}
        verdicts = ver.get("verdicts", [])
        flagged = [v for v in verdicts if v.get("verdict") != "CONFIRMED"]
        vc = {}
        for v in verdicts:
            vc[v["verdict"]] = vc.get(v["verdict"], 0) + 1

        parts = []
        parts.append(f"<!-- Generated from deep-research workflow. Adversarial verification: {vc}. -->\n")
        parts.append(note["markdown"].rstrip() + "\n")

        if flagged:
            parts.append("\n---\n\n## ⚠️ Post-verification corrections\n")
            parts.append("Adversarial fact-check flagged the following claims. Treat the corrected "
                         "statements below as authoritative over the body text above.\n")
            for v in flagged:
                parts.append(f"\n- **[{v['verdict']}]** {v['claim']}")
                if v.get("correction"):
                    parts.append(f"\n  - **Correction:** {v['correction']}")
                if v.get("evidence"):
                    parts.append(f"\n  - *Evidence:* {v['evidence']}")
            parts.append("\n")

        # per-note sources (numbered to match inline [n] markers)
        parts.append("\n---\n\n## Sources (this note)\n")
        for i, s in enumerate(note["sources"], 1):
            tag = "primary" if s.get("primary") else "secondary"
            parts.append(f"\n[{i}] {s['title']} — {s['url']} ({tag}) — {s['supports']}")
        parts.append("\n")

        w(os.path.join(RES, e["key"] + ".md"), "".join(parts))
        print(f"wrote research/{e['key']}.md  (sources={len(note['sources'])}, verdicts={vc})")

    # ---- global deduped SOURCES.md ----
    by_url = {}
    for e in entries:
        for s in e["note"]["sources"]:
            url = s["url"].strip()
            rec = by_url.setdefault(url, {"title": s["title"], "primary": bool(s.get("primary")),
                                          "supports": set(), "notes": set()})
            rec["notes"].add(e["key"])
            rec["supports"].add(s["supports"])
            rec["primary"] = rec["primary"] or bool(s.get("primary"))
            if len(s["title"]) > len(rec["title"]):
                rec["title"] = s["title"]

    ordered = sorted(by_url.items(), key=lambda kv: (not kv[1]["primary"], kv[1]["title"].lower()))
    n_primary = sum(1 for _, r in ordered if r["primary"])
    lines = ["# SOURCES — RAM Crusher feasibility study\n",
             f"\nDeduplicated bibliography from the deep-research phase. "
             f"**{len(ordered)} unique sources** ({n_primary} primary: papers / official docs / vendor spec sheets).\n"]
    for i, (url, r) in enumerate(ordered, 1):
        tag = "**primary**" if r["primary"] else "secondary"
        cites = ", ".join(sorted(r["notes"]))
        supports = "; ".join(sorted(x for x in r["supports"] if x))[:240]
        lines.append(f"\n{i}. {r['title']} — <{url}> ({tag}) — cited by: {cites}. {supports}")
    lines.append("\n")
    w(os.path.join(ROOT, "SOURCES.md"), "".join(lines))
    print(f"wrote SOURCES.md ({len(ordered)} unique sources, {n_primary} primary)")

    # ---- VERIFICATION.md ----
    vlines = ["# VERIFICATION — adversarial fact-check of research notes\n",
              "\nEach note's load-bearing claims were checked against primary sources by an "
              "independent adversarial verifier instructed to refute by default.\n"]
    total = {"CONFIRMED": 0, "REVISED": 0, "REFUTED": 0}
    for e in entries:
        ver = e.get("verify") or {}
        verdicts = ver.get("verdicts", [])
        for v in verdicts:
            total[v["verdict"]] = total.get(v["verdict"], 0) + 1
        vc = {}
        for v in verdicts:
            vc[v["verdict"]] = vc.get(v["verdict"], 0) + 1
        vlines.append(f"\n## {e['key']} — {e['title']}\n")
        vlines.append(f"\n**Tally:** {vc}\n")
        if ver.get("overall"):
            vlines.append(f"\n**Overall:** {ver['overall']}\n")
        for v in verdicts:
            if v["verdict"] == "CONFIRMED":
                continue
            vlines.append(f"\n- **[{v['verdict']}]** {v['claim']}")
            if v.get("correction"):
                vlines.append(f"\n  - Correction: {v['correction']}")
    vlines.insert(2, f"\n**Global tally:** {total}. Notes ingested: {len(entries)}. "
                     f"Missing/failed workstreams handled separately: 02-soviet-lineage.\n")
    w(os.path.join(RES, "VERIFICATION.md"), "".join(vlines))
    print(f"wrote research/VERIFICATION.md (global tally {total})")


if __name__ == "__main__":
    main()
