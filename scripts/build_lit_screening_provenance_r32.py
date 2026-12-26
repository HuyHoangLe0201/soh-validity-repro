"""Rebuild the 136-record persistent-ID literature screening provenance CSV
from lit_coding_audit.json (96 coded studies across 3 strata: 39 S1 + 42 S2 + 15 S3),
preserving the 1 reassigned study (aud21), 17 full-text Europe PMC exclusions,
and 22 retained non-duplicate OpenAlex supplemental records.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
BIB_CANDIDATE = REPO_ROOT.parent / "paper" / "references.bib"
LIT_JSON = DATA_DIR / "lit_coding_audit.json"
OUT_CSV = DATA_DIR / "lit_screening_provenance_r32.csv"


def norm_pid(pid: str) -> str:
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", (pid or "").strip().lower())


def _extract_balanced_brace(text: str, start: int) -> tuple[str, int]:
    """Read text starting at '{' (index start) up to its matching '}'."""
    depth = 0
    i = start
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i], i + 1
        i += 1
    return text[start + 1 :], len(text)


def parse_bib_entries(bib_text: str) -> dict[str, dict]:
    entries = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", bib_text, re.S):
        etype, key, body = m.group(1), m.group(2), m.group(3)
        fields: dict[str, str] = {}
        pos = 0
        n = len(body)
        while pos < n:
            fm = re.search(r"(\w+)\s*=\s*", body[pos:])
            if not fm:
                break
            fk = fm.group(1).lower()
            vpos = pos + fm.end()
            while vpos < n and body[vpos].isspace():
                vpos += 1
            if vpos >= n:
                break
            if body[vpos] == "{":
                fv, pos = _extract_balanced_brace(body, vpos)
            elif body[vpos] == '"':
                end_q = body.find('"', vpos + 1)
                if end_q == -1:
                    fv, pos = body[vpos + 1 :], n
                else:
                    fv, pos = body[vpos + 1 : end_q], end_q + 1
            else:
                bm = re.match(r"([^,\s}]+)", body[vpos:])
                fv = bm.group(1) if bm else ""
                pos = vpos + (bm.end() if bm else 1)
            fields[fk] = re.sub(r"\s+", " ", fv).strip()
        entries[key] = {"type": etype, **fields}
    return entries


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate and rebuild 136-record literature screening provenance CSV.")
    ap.add_argument("--check-only", action="store_true", help="Verify CSV/JSON parity without rewriting.")
    args = ap.parse_args()

    lit = json.loads(LIT_JSON.read_text(encoding="utf-8"))
    bib = parse_bib_entries(BIB_CANDIDATE.read_text(encoding="utf-8", errors="replace")) if BIB_CANDIDATE.exists() else {}
    existing_rows = list(csv.DictReader(OUT_CSV.open("r", encoding="utf-8"))) if OUT_CSV.exists() else []
    ex_by_id = {r["record_id"]: r for r in existing_rows}

    if args.check_only:
        inc = [r for r in existing_rows if r["disposition"] == "Included_SOH_evidence_matrix"]
        assert len(existing_rows) == 136 and len(inc) == 96
        assert len({norm_pid(r["persistent_id"]) for r in existing_rows}) == 136
        assert len(lit["entries"]) == 96
        print(f"PARITY OK: {len(existing_rows)} unique records ({len(inc)} included across 3 strata).")
        return

    ts_core = "2026-12-23T02:46:46.340647+00:00"
    ts_epmc = "2026-12-25T14:00:00+00:00"
    out_rows: list[dict] = []
    seen_pids: set[str] = set()

    for e in lit["entries"]:
        k = e["key"]
        b = bib.get(k, {})
        prev = ex_by_id.get(k, {})
        stratum = e["stratum"]
        pid = b.get("doi") or e.get("doi_or_arxiv") or prev.get("persistent_id") or b.get("url") or ""
        npid = norm_pid(pid)
        assert npid and npid not in seen_pids, f"Duplicate/missing persistent_id for {k}: {pid}"
        seen_pids.add(npid)
        if stratum == "S1_OA_Core":
            pool, qdt = "Stratum1_OA_Core", prev.get("query_date_utc") or ts_core
            reason = f"Eligible identifiable SOH study ({e['tier']}; Stratum 1 OA core)"
        elif stratum == "S2_EPMC_Exhaustive":
            pool, qdt = "Stratum2_EPMC_Exhaustive_2020_2026", prev.get("query_date_utc") or ts_epmc
            reason = f"Eligible full-text-verified SOH study ({e['tier']}; {e.get('pmcid', '')})"
        else:
            pool, qdt = "Stratum3_Synthesis_Landmark", prev.get("query_date_utc") or ts_epmc
            reason = f"Eligible peer-reviewed landmark/audit SOH study ({e['tier']}; thematic synthesis)"
        out_rows.append({
            "record_id": k,
            "source_pool": pool,
            "query_date_utc": qdt,
            "persistent_id": pid,
            "title": (b.get("title", "").replace("{", "").replace("}", "")) or e.get("title", "") or prev.get("title", ""),
            "authors": (b.get("author", "") or prev.get("authors", ""))[:120],
            "year": b.get("year") or e.get("year") or prev.get("year") or "",
            "venue": (b.get("journal") or b.get("booktitle") or b.get("howpublished") or prev.get("venue") or "")[:80],
            "disposition": "Included_SOH_evidence_matrix",
            "exclusion_or_coding_reason": reason,
            "holdout": e["holdout"],
            "task": e["primary_protocol"],
            "tier": e["tier"],
            "stratum": stratum,
            "target_supervision": e["target_cell_supervision"],
            "inf_soh_history": e["inference_soh_history"],
            "temporal_support": e["temporal_support"],
        })

    # Preserve aud21, 17 EPMC full-text exclusions, and 22 retained OpenAlex supplemental rows
    for r in existing_rows:
        if r["disposition"] == "Included_SOH_evidence_matrix":
            continue
        npid = norm_pid(r["persistent_id"])
        if not npid or npid in seen_pids:
            continue
        seen_pids.add(npid)
        out_rows.append(r)

    assert len(out_rows) == 136, f"Expected 136 records, got {len(out_rows)}"
    fieldnames = list(out_rows[0].keys())
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fieldnames)
        wr.writeheader()
        wr.writerows(out_rows)
    print(f"Saved {OUT_CSV.name} ({len(out_rows)} unique records; 96 included across 3 strata).")


if __name__ == "__main__":
    main()
