#!/usr/bin/env python3
"""
Build the EV-news Overall Dashboard.

Reads the Step 0 machine-readable outputs (JSONL / Parquet) and produces a
single, self-contained `index.html` that:
  Part 1 - summarises the original dataset (the faithful parse of the 120 DOCX,
           i.e. articles_raw.jsonl) by newspaper, year, lean, period, metadata.
  Part 2 - documents the Step 0 cleaning pipeline with full transparency:
           per-stage retained/dropped counts, which newspapers are affected,
           and searchable drill-down tables of EVERY dropped / excluded article.

Design notes (see overall_dashboard/README.md):
  * Counts are computed DIRECTLY from the machine-readable files. step0_report.txt
    is used ONLY as a reconciliation check, never as the source of truth.
  * Article-level reconciliation is verified BY article_id (not just row counts),
    and the result is surfaced in a "Data integrity" panel in the dashboard.
  * Drill-down tables embed a MINIMAL field set (no body text) for responsiveness.
  * JS libraries are vendored under ./vendor for fully-offline rendering.

Run:  cd overall_dashboard && ../.venv/bin/python build_dashboard.py
"""

from __future__ import annotations

import base64
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DATA = BASE / "00_Data"
RAW_DOCX_DIR = DATA / "News_articles_EVs"
CLEAN = DATA / "cleaned_dataset"

F_RAW = CLEAN / "articles_raw.jsonl"
F_DEDUP = CLEAN / "articles_dedup_within_source.jsonl"
F_FILTERED = CLEAN / "articles_ev_filtered.jsonl"
F_EXCLUDED = CLEAN / "articles_ev_filter_excluded.jsonl"
F_AUDIT = CLEAN / "dedup_audit.jsonl"
F_SENTENCES = CLEAN / "sentences_ev_filtered.parquet"
F_PARAGRAPHS = CLEAN / "paragraphs_ev_filtered.parquet"   # paragraph boundaries (analysed set)
F_REPORT = CLEAN / "step0_report.txt"
F_SENT_HIST = CLEAN / "sentences_per_article_histogram.png"

OUT_DATA = HERE / "data"
SHARD_DIR = OUT_DATA / "bodies"   # lazy-loaded full-text shards (one per article_id hex prefix)
OUT_HTML = HERE / "index.html"
# Clean, collaborator-facing variant: only Step 1 (frame validation) + Step 2a
# (results summary + paragraph validation). Same data/JS; trimmed nav + results-mode flag.
OUT_RESULTS = HERE / "dashboard_results.html"
VENDOR = HERE / "vendor"

# Step 1 main-frame human-validation set (optional side-car; built by
# step1a .../t6_build_human_validation_set.py). If present, the dashboard adds a
# "Step 1 · frame validation" view.
F_STEP1_VAL = DATA / "dataset_for_human_validation" / "step1_main_frame_validation.json"
# Step 2a subtopic-discovery side-car (built by
# step2_subtopic_analysis/step2a_subtopic_discovery/t3_finalize_outputs.py). If present,
# the dashboard adds a "Step 2 · Subtopic Discovery" view.
F_STEP2_VAL = DATA / "dataset_for_human_validation" / "step2_subtopic_validation.json"
# Archived OLD-version side-car (gpt-5-nano extraction run), kept so the Step 2 view can
# offer a model toggle between the new (gpt-5.4-nano) and old (gpt-5-nano) runs.
F_STEP2_VAL_OLD = DATA / "dataset_for_human_validation" / "step2_subtopic_validation.gpt-5-nano.json"
# Optional model-comparison (A/B) artifact from ab_extraction_model.py.
F_STEP2_AB = DATA / "dataset_for_human_validation" / "step2_model_comparison.json"
# Step 2a-4 parent-theme roll-up (built by t4_parent_themes.py). New (gpt-5.4-nano) run only.
F_STEP2_PARENT = DATA / "dataset_for_human_validation" / "step2_parent_themes.json"

YEARS = list(range(2015, 2025))

# Required vs optional columns. Missing required -> hard error.
# Missing optional -> warning, the dependent panel/column is skipped.
REQUIRED = {
    F_RAW: ["article_id", "newspaper", "year"],
    F_AUDIT: ["dropped_id", "kept_id", "reason"],
    F_EXCLUDED: ["article_id", "newspaper", "year"],
}
OPTIONAL_OVERVIEW = ["lean", "outlet_family", "period", "section", "author",
                     "highlight", "date", "edition", "page", "word_count",
                     "too_short", "has_body", "parse_warnings"]

WARNINGS: list[str] = []


def warn(msg: str) -> None:
    WARNINGS.append(msg)
    print(f"  [WARN] {msg}")


def die(msg: str) -> None:
    print(f"\n[ERROR] {msg}\n", file=sys.stderr)
    sys.exit(1)


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
def require_files() -> None:
    missing = [str(p) for p in (F_RAW, F_DEDUP, F_FILTERED, F_EXCLUDED, F_AUDIT)
               if not p.exists()]
    if missing:
        die("Required cleaned-dataset files are missing:\n  - " + "\n  - ".join(missing)
            + f"\n\nExpected under: {CLEAN}")


def iter_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


ID_RE = re.compile(rb'"article_id"\s*:\s*"([^"]+)"')


def id_set(path: Path) -> set[str]:
    """Fast article_id extraction (regex on bytes, no full JSON parse)."""
    out: set[str] = set()
    with open(path, "rb") as fh:
        for line in fh:
            m = ID_RE.search(line)
            if m:
                out.add(m.group(1).decode("utf-8"))
    return out


def validate_schema(path: Path, sample: dict, required: list[str],
                    optional: list[str] | None = None) -> set[str]:
    """Return the set of available optional fields; hard-error on missing required."""
    keys = set(sample.keys())
    miss_req = [c for c in required if c not in keys]
    if miss_req:
        die(f"{path.name} is missing required column(s): {miss_req}\n"
            f"Found columns: {sorted(keys)}")
    available = set()
    for c in (optional or []):
        if c in keys:
            available.add(c)
        else:
            warn(f"{path.name}: optional field '{c}' absent - dependent output skipped.")
    return available


# --------------------------------------------------------------------------- #
# Step 1: DOCX inventory
# --------------------------------------------------------------------------- #
def docx_inventory() -> dict:
    print("- Scanning DOCX inventory ...")
    if not RAW_DOCX_DIR.exists():
        warn(f"DOCX directory not found: {RAW_DOCX_DIR} - inventory skipped.")
        return {"available": False}
    papers = sorted(p.name for p in RAW_DOCX_DIR.iterdir() if p.is_dir())
    matrix = {np: {y: 0 for y in YEARS} for np in papers}
    total_files = 0
    total_bytes = 0
    year_re = re.compile(r"_(\d{4})_")
    for np in papers:
        for f in (RAW_DOCX_DIR / np).glob("*.DOCX"):
            total_files += 1
            total_bytes += f.stat().st_size
            m = year_re.search(f.name)
            if m and int(m.group(1)) in matrix[np]:
                matrix[np][int(m.group(1))] += 1
        for f in (RAW_DOCX_DIR / np).glob("*.docx"):
            if f.suffix == ".docx":
                total_files += 1
                total_bytes += f.stat().st_size
                m = year_re.search(f.name)
                if m and int(m.group(1)) in matrix[np]:
                    matrix[np][int(m.group(1))] += 1
    missing = [f"{np} {y}" for np in papers for y in YEARS if matrix[np][y] == 0]
    return {
        "available": True,
        "newspapers": papers,
        "years": YEARS,
        "matrix": [[matrix[np][y] for y in YEARS] for np in papers],
        "total_files": total_files,
        "total_mb": round(total_bytes / 1e6, 1),
        "missing_cells": missing,
    }


def load_paragraph_map() -> dict[str, list[str]]:
    """Return {article_id: [paragraph_text, ...]} ordered by paragraph_index, from
    the Step 0 paragraph parquet (analysed corpus only). Empty dict if absent or
    pandas/pyarrow unavailable, so the Article-lookup body falls back to the flat
    body_text blob for those articles."""
    if not F_PARAGRAPHS.exists():
        warn(f"Paragraph parquet not found ({F_PARAGRAPHS}); lookup uses flat body text.")
        return {}
    try:
        import pandas as pd  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        warn(f"pandas unavailable ({e}); lookup uses flat body text.")
        return {}
    pdf = pd.read_parquet(F_PARAGRAPHS, columns=["article_id", "paragraph_index", "paragraph_text"])
    pdf = pdf.sort_values(["article_id", "paragraph_index"])
    out: dict[str, list[str]] = {}
    for aid, grp in pdf.groupby("article_id", sort=False):
        out[aid] = [str(t) for t in grp["paragraph_text"].tolist()]
    print(f"- Loaded paragraph structure for {len(out)} analysed articles (Article lookup)")
    return out


# --------------------------------------------------------------------------- #
# Steps 4-5: load raw + compute overview aggregates
# --------------------------------------------------------------------------- #
def load_overview(dropped_detail: dict, excluded_ids: set) -> tuple:
    """Single pass over articles_raw.jsonl.

    Returns (overview, raw_matrix[np][year], newspapers_sorted,
             all_articles dict, raw_ids set).

    `dropped_detail` maps a dedup-dropped article_id -> (reason, level, kept_id);
    `excluded_ids` is the set of EV-filter-excluded article_ids. These let us tag
    every raw article with its final fate while reading raw only once.
    """
    print("- Reading articles_raw.jsonl (overview + Stage 1 QC + article browser) ...")
    first = next(iter_jsonl(F_RAW))
    avail = validate_schema(F_RAW, first, REQUIRED[F_RAW], OPTIONAL_OVERVIEW)

    para_map = load_paragraph_map()   # {aid: [paragraphs]} for analysed articles

    by_np = Counter()
    by_year = Counter()
    by_lean = Counter()
    by_family = Counter()
    by_period = Counter()
    matrix = defaultdict(lambda: defaultdict(int))
    meta_present = Counter()
    meta_total = 0
    wc_buckets = Counter()
    warnings = Counter()
    too_short = 0
    has_body_false = 0

    all_rows = []
    raw_ids = set()
    status_by_np = {}  # np -> Counter of statuses
    shards = defaultdict(dict)  # hex prefix -> {article_id: full-text record}

    WC_EDGES = [(0, 100), (100, 250), (250, 500), (500, 1000), (1000, 2000),
                (2000, 10 ** 9)]
    WC_LABELS = ["<100", "100-249", "250-499", "500-999", "1000-1999", "2000+"]
    meta_fields = [f for f in ("author", "section", "highlight", "date", "edition", "page")
                   if f in avail]

    for a in iter_jsonl(F_RAW):
        meta_total += 1
        aid = a["article_id"]
        np = a["newspaper"]
        y = a.get("year")
        raw_ids.add(aid)
        by_np[np] += 1
        if y is not None:
            by_year[y] += 1
            matrix[np][y] += 1
        if "lean" in avail:
            by_lean[a.get("lean") or "Unknown"] += 1
        if "outlet_family" in avail:
            by_family[a.get("outlet_family") or "Unknown"] += 1
        if "period" in avail:
            by_period[a.get("period") or "Unknown"] += 1
        for f in meta_fields:
            v = a.get(f)
            if v not in (None, "", []):
                meta_present[f] += 1
        if "word_count" in avail:
            wc = a.get("word_count") or 0
            for (lo, hi), lab in zip(WC_EDGES, WC_LABELS):
                if lo <= wc < hi:
                    wc_buckets[lab] += 1
                    break
        if "parse_warnings" in avail:
            for w in (a.get("parse_warnings") or []):
                warnings[w] += 1
        if a.get("too_short"):
            too_short += 1
        if "has_body" in avail and a.get("has_body") is False:
            has_body_false += 1

        # ---- final fate for the article browser ----
        if aid in dropped_detail:
            reason, level, kept_id = dropped_detail[aid]
            status = ST_DUP
            detail = f"L{level} {reason} → kept {kept_id}"
        elif aid in excluded_ids:
            status = ST_EXC
            detail = "no EV keyword rule matched"
        else:
            status = ST_RET
            detail = ""
        all_rows.append([aid, np, y, a.get("date", ""), a.get("headline", ""),
                         a.get("word_count"), status, detail])
        status_by_np.setdefault(np, Counter())[status] += 1

        # full-text shard record (lazy-loaded by the Article Lookup tab).
        # Prefer paragraph blocks ("p") where the analysed-set parquet has them so
        # the lookup shows real paragraphs; fall back to the flat body blob ("b")
        # for dropped/excluded articles (not in the paragraph set). We store one or
        # the other, never both, since paragraphs rejoin to body_text exactly.
        prefix = aid[0].lower() if aid and aid[0].lower() in "0123456789abcdef" else "0"
        rec = {
            "l": a.get("lean") or "",
            "a": a.get("author") or "",
            "s": a.get("section") or "",
            "hi": a.get("highlight") or "",
        }
        paras = para_map.get(aid)
        if paras:
            rec["p"] = paras
        else:
            rec["b"] = a.get("body_text") or ""
        shards[prefix][aid] = rec

    _write_body_shards(shards)
    newspapers = sorted(by_np)
    overview = {
        "n_articles": meta_total,
        "by_newspaper": {np: by_np[np] for np in newspapers},
        "by_year": {str(y): by_year.get(y, 0) for y in YEARS},
        "matrix_raw": [[matrix[np][y] for y in YEARS] for np in newspapers],
        "newspapers": newspapers,
        "years": YEARS,
        "by_lean": dict(by_lean.most_common()),
        "by_outlet_family": dict(by_family.most_common()),
        "by_period": {k: by_period[k] for k in sorted(by_period)},
        "metadata_completeness": {f: round(100 * meta_present[f] / meta_total, 1)
                                  for f in meta_fields},
        "word_count_buckets": {lab: wc_buckets.get(lab, 0) for lab in WC_LABELS}
        if "word_count" in avail else {},
        "parse_warnings": dict(warnings.most_common()),
        "too_short": too_short,
        "has_body_false": has_body_false,
    }
    all_articles = {
        "columns": ALL_COLS,
        "rows": all_rows,
        "n": len(all_rows),
        "statuses": [ST_RET, ST_DUP, ST_EXC],
        "status_by_newspaper": {
            np: {ST_RET: status_by_np[np][ST_RET],
                 ST_DUP: status_by_np[np][ST_DUP],
                 ST_EXC: status_by_np[np][ST_EXC]}
            for np in newspapers},
        "status_totals": {
            ST_RET: sum(c[ST_RET] for c in status_by_np.values()),
            ST_DUP: sum(c[ST_DUP] for c in status_by_np.values()),
            ST_EXC: sum(c[ST_EXC] for c in status_by_np.values()),
        },
    }
    return overview, matrix, newspapers, all_articles, raw_ids


# --------------------------------------------------------------------------- #
# Steps 7-8: dedup drops + EV exclusions (drill-down tables)
# --------------------------------------------------------------------------- #
DEDUP_COLS = ["dropped_id", "newspaper", "year", "dropped_headline", "reason",
              "level", "similarity", "kept_id", "kept_headline"]
EV_COLS = ["article_id", "newspaper", "year", "headline", "ev_relevance_score",
           "ev_strong_keyword_count_total", "ev_context_keyword_count_total"]
ALL_COLS = ["article_id", "newspaper", "year", "date", "headline",
            "word_count", "status", "detail"]

# Final fate of every raw article (the three are mutually exclusive and sum to raw).
ST_RET = "Retained"
ST_DUP = "Dropped: duplicate"
ST_EXC = "Excluded: off-topic"


def load_dedup_drops() -> dict:
    print("- Reading dedup_audit.jsonl (Stage 2 drops) ...")
    first = next(iter_jsonl(F_AUDIT))
    validate_schema(F_AUDIT, first, REQUIRED[F_AUDIT])
    rows = []
    by_np = Counter()
    by_level = Counter()
    by_reason = Counter()
    for d in iter_jsonl(F_AUDIT):
        np = d.get("dropped_newspaper") or d.get("newspaper") or "Unknown"
        yr = d.get("dropped_year")
        lvl = d.get("level")
        rows.append([
            d.get("dropped_id", ""), np, yr,
            d.get("dropped_headline", ""), d.get("reason", ""),
            lvl, d.get("similarity"),
            d.get("kept_id", ""), d.get("kept_headline", ""),
        ])
        by_np[np] += 1
        by_level[f"Level {lvl}" if lvl is not None else "Unknown"] += 1
        by_reason[d.get("reason", "unknown")] += 1
    return {
        "columns": DEDUP_COLS,
        "rows": rows,
        "n": len(rows),
        "by_newspaper": dict(by_np.most_common()),
        "by_level": dict(by_level.most_common()),
        "by_reason": dict(by_reason.most_common()),
    }


def load_ev_exclusions() -> tuple[dict, dict, dict]:
    """Returns (table dict, excluded_matrix[np][year], cross_outlet_in_excluded)."""
    print("- Reading articles_ev_filter_excluded.jsonl (Stage 3 exclusions) ...")
    first = next(iter_jsonl(F_EXCLUDED))
    avail = validate_schema(F_EXCLUDED, first, REQUIRED[F_EXCLUDED],
                            ["headline", "ev_relevance_score", "ev_relevance_rule",
                             "ev_strong_keyword_count_total",
                             "ev_context_keyword_count_total",
                             "is_cross_outlet_duplicate"])
    rows = []
    by_np = Counter()
    matrix = defaultdict(lambda: defaultdict(int))
    cross_outlet = 0
    for a in iter_jsonl(F_EXCLUDED):
        np = a["newspaper"]
        yr = a.get("year")
        rows.append([
            a.get("article_id", ""), np, yr, a.get("headline", ""),
            a.get("ev_relevance_score"),
            a.get("ev_strong_keyword_count_total"),
            a.get("ev_context_keyword_count_total"),
        ])
        by_np[np] += 1
        if yr is not None:
            matrix[np][yr] += 1
        if a.get("is_cross_outlet_duplicate"):
            cross_outlet += 1
    table = {
        "columns": EV_COLS,
        "rows": rows,
        "n": len(rows),
        "by_newspaper": dict(by_np.most_common()),
    }
    return table, matrix, cross_outlet


def load_filtered_overview() -> dict:
    """Single pass over articles_ev_filtered.jsonl (the 12,020 retained articles):
    Part 3 dataset-composition overview + retained pass-rule distribution +
    cross-outlet count (folds three former scans into one read)."""
    print("- Reading articles_ev_filtered.jsonl (Part 3 analysed-dataset overview) ...")
    by_np = Counter(); by_year = Counter(); by_lean = Counter()
    by_family = Counter(); by_period = Counter()
    matrix = defaultdict(lambda: defaultdict(int))
    lean_year = defaultdict(lambda: defaultdict(int))   # lean -> year -> count
    wc_buckets = Counter(); score_buckets = Counter()
    rules = Counter(); stages = Counter()
    cross_outlet = 0; n = 0

    WC_EDGES = [(0, 100), (100, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 10 ** 9)]
    WC_LABELS = ["<100", "100-249", "250-499", "500-999", "1000-1999", "2000+"]
    SC_EDGES = [(0, 2), (2, 3), (3, 5), (5, 10), (10, 20), (20, 10 ** 9)]
    SC_LABELS = ["1-<2", "2-<3", "3-<5", "5-<10", "10-<20", "20+"]

    for a in iter_jsonl(F_FILTERED):
        n += 1
        np = a["newspaper"]; y = a.get("year")
        by_np[np] += 1
        if y is not None:
            by_year[y] += 1; matrix[np][y] += 1
        lean = a.get("lean") or "Unknown"
        by_lean[lean] += 1
        if y is not None:
            lean_year[lean][y] += 1
        by_family[a.get("outlet_family") or "Unknown"] += 1
        by_period[a.get("period") or "Unknown"] += 1
        wc = a.get("word_count") or 0
        for (lo, hi), lab in zip(WC_EDGES, WC_LABELS):
            if lo <= wc < hi:
                wc_buckets[lab] += 1; break
        sc = a.get("ev_relevance_score") or 0
        for (lo, hi), lab in zip(SC_EDGES, SC_LABELS):
            if lo <= sc < hi:
                score_buckets[lab] += 1; break
        r = a.get("ev_relevance_rule")
        if r:
            rules[r] += 1
        st = a.get("ev_relevance_stageA")
        if st:
            stages[st] += 1
        if a.get("is_cross_outlet_duplicate"):
            cross_outlet += 1

    newspapers = sorted(by_np)
    return {
        "n": n,
        "newspapers": newspapers,
        "years": YEARS,
        "by_newspaper": {np: by_np[np] for np in newspapers},
        "by_year": {str(y): by_year.get(y, 0) for y in YEARS},
        "matrix": [[matrix[np][y] for y in YEARS] for np in newspapers],
        "by_lean": dict(by_lean.most_common()),
        "by_outlet_family": dict(by_family.most_common()),
        "by_period": {k: by_period[k] for k in sorted(by_period)},
        "lean_by_year": {L: [lean_year[L].get(y, 0) for y in YEARS] for L in by_lean},
        "word_count_buckets": {lab: wc_buckets.get(lab, 0) for lab in WC_LABELS},
        "score_buckets": {lab: score_buckets.get(lab, 0) for lab in SC_LABELS},
        "rule_distribution": {"rules": dict(rules.most_common()),
                              "stages": dict(stages.most_common())},
        "cross_outlet": cross_outlet,
    }


# --------------------------------------------------------------------------- #
# Step 10: sentence statistics (pyarrow, memory-light)
# --------------------------------------------------------------------------- #
def sentence_stats() -> dict:
    print("- Reading sentence stats from parquet (2 columns) ...")
    try:
        import pyarrow.parquet as pq
    except Exception as e:  # pragma: no cover
        warn(f"pyarrow unavailable ({e}); sentence stats skipped.")
        return {"available": False}
    if not F_SENTENCES.exists():
        warn(f"{F_SENTENCES.name} not found; sentence stats skipped.")
        return {"available": False}

    schema = pq.ParquetFile(F_SENTENCES).schema_arrow.names
    cols = [c for c in ("sentence_word_count", "sentence_contains_ev_keyword")
            if c in schema]
    tbl = pq.read_table(F_SENTENCES, columns=cols)
    total = tbl.num_rows
    wc = tbl.column("sentence_word_count").to_numpy() if "sentence_word_count" in cols else None
    ev = tbl.column("sentence_contains_ev_keyword").to_pylist() if \
        "sentence_contains_ev_keyword" in cols else None

    dropped = int((wc < 5).sum()) if wc is not None else None
    kept = (total - dropped) if dropped is not None else None
    ev_n = int(sum(1 for x in ev if x)) if ev is not None else None
    return {
        "available": True,
        "total": total,
        "dropped_lt5": dropped,
        "kept": kept,
        "ev_keyword": ev_n,
        "ev_pct": round(100 * ev_n / total, 1) if ev_n is not None else None,
    }


# --------------------------------------------------------------------------- #
# Step 9: article-id consistency / integrity checks
# --------------------------------------------------------------------------- #
def integrity_checks(raw_ids, dedup_ids, filt_ids, excl_ids,
                     dropped_ids, kept_ids) -> dict:
    print("- Running article-id consistency checks ...")
    checks = []

    def add(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    drop_orphans = dropped_ids - raw_ids
    add("Dropped ids exist in raw", not drop_orphans,
        f"{len(dropped_ids)} dropped, {len(drop_orphans)} not found in raw")
    drop_leak = dropped_ids & dedup_ids
    add("Dropped ids absent from deduped set", not drop_leak,
        f"{len(drop_leak)} dropped ids still present after dedup")
    kept_not_raw = kept_ids - raw_ids
    add("Kept ids are real articles (exist in raw)", not kept_not_raw,
        f"{len(kept_ids)} kept ids, {len(kept_not_raw)} not found in raw")
    # A kept_id from one dedup level may itself be dropped at a later level
    # (multi-level chaining); such ids are valid as long as they were dropped.
    kept_unresolved = (kept_ids - dedup_ids) - dropped_ids
    add("Kept ids resolve (survive dedup, or dropped at a later level)",
        not kept_unresolved,
        f"{len(kept_ids - dedup_ids)} kept ids dropped later (chaining), "
        f"{len(kept_unresolved)} unexplained")
    excl_orphans = excl_ids - dedup_ids
    add("Excluded ids exist in deduped set", not excl_orphans,
        f"{len(excl_ids)} excluded, {len(excl_orphans)} not found in deduped set")
    excl_leak = excl_ids & filt_ids
    add("Excluded ids absent from filtered set", not excl_leak,
        f"{len(excl_leak)} excluded ids leaked into filtered set")
    rec1 = (len(raw_ids) - len(dropped_ids)) == len(dedup_ids)
    add("Reconcile by id: raw - dropped = deduped", rec1,
        f"{len(raw_ids)} - {len(dropped_ids)} = {len(raw_ids) - len(dropped_ids)} vs {len(dedup_ids)}")
    rec2 = (len(dedup_ids) - len(excl_ids)) == len(filt_ids)
    add("Reconcile by id: deduped - excluded = filtered", rec2,
        f"{len(dedup_ids)} - {len(excl_ids)} = {len(dedup_ids) - len(excl_ids)} vs {len(filt_ids)}")

    all_ok = all(c["ok"] for c in checks)
    return {"checks": checks, "all_ok": all_ok}


# --------------------------------------------------------------------------- #
# Step 11: reconciliation vs step0_report.txt (check only)
# --------------------------------------------------------------------------- #
def reconcile_report(funnel: dict) -> dict:
    if not F_REPORT.exists():
        warn("step0_report.txt not found; reconciliation skipped.")
        return {"available": False}
    txt = F_REPORT.read_text(encoding="utf-8", errors="ignore")

    def grab(pat):
        m = re.search(pat, txt)
        return int(m.group(1)) if m else None

    report = {
        "raw": grab(r"Total articles parsed:\s*(\d+)"),
        "dedup": grab(r"After dedup:\s*(\d+)"),
        "filtered": grab(r"After filter:\s*(\d+)"),
        "sentences": grab(r"Total sentences:\s*(\d+)"),
        "sentences_clean": grab(r"After:\s*(\d+)"),
    }
    computed = {
        "raw": funnel["raw"], "dedup": funnel["dedup"], "filtered": funnel["filtered"],
        "sentences": funnel.get("sentences"), "sentences_clean": funnel.get("sentences_clean"),
    }
    rows = []
    all_match = True
    for k in report:
        r, c = report[k], computed.get(k)
        match = (r == c) if (r is not None and c is not None) else None
        if match is False:
            all_match = False
        rows.append({"metric": k, "report": r, "computed": c, "match": match})
        flag = "OK" if match else ("n/a" if match is None else "MISMATCH")
        print(f"    [{flag}] {k}: report={r} computed={c}")
    return {"available": True, "rows": rows, "all_match": all_match}


# --------------------------------------------------------------------------- #
# Vendoring
# --------------------------------------------------------------------------- #
VENDOR_FILES = {
    "plotly.min.js": "https://cdn.plot.ly/plotly-2.35.2.min.js",
    "simple-datatables.js": "https://cdn.jsdelivr.net/npm/simple-datatables@9.0.3/dist/umd/simple-datatables.js",
    "simple-datatables.css": "https://cdn.jsdelivr.net/npm/simple-datatables@9.0.3/dist/style.css",
}


def ensure_vendor() -> bool:
    VENDOR.mkdir(exist_ok=True)
    missing = [n for n in VENDOR_FILES if not (VENDOR / n).exists()
               or (VENDOR / n).stat().st_size < 1000]
    if not missing:
        return True
    print(f"- Vendor files missing ({missing}); attempting one-time download ...")
    import urllib.request
    ok = True
    for n in missing:
        try:
            urllib.request.urlretrieve(VENDOR_FILES[n], VENDOR / n)
            print(f"    downloaded {n}")
        except Exception as e:
            ok = False
            warn(f"could not download {n}: {e}")
    if not ok:
        print("\n  [ACTION REQUIRED] Place these files in ./vendor/ for offline charts/tables:")
        for n in missing:
            print(f"    {n}  <-  {VENDOR_FILES[n]}")
        print("  The dashboard will still build but charts/tables degrade until present.\n")
    return ok


# --------------------------------------------------------------------------- #
# Render
# --------------------------------------------------------------------------- #
def b64_png(path: Path) -> str | None:
    if not path.exists():
        return None
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def write_outputs(payload: dict, dedup: dict, ev: dict, all_articles: dict) -> None:
    OUT_DATA.mkdir(exist_ok=True)
    # Small machine-readable summary exports (not the same data as the CSV tables).
    (OUT_DATA / "overview.json").write_text(json.dumps(payload["overview"], indent=2))
    (OUT_DATA / "funnel.json").write_text(json.dumps(payload["funnel"], indent=2))
    (OUT_DATA / "filtered_overview.json").write_text(json.dumps(payload["filtered"], indent=2))
    # The drill-down tables are offered as a single download format (CSV). The page
    # itself never reads these files — table data is embedded inline in index.html —
    # so we keep one format per dataset rather than duplicating each as JSON + CSV.
    _write_csv(OUT_DATA / "all_articles.csv", all_articles["columns"], all_articles["rows"])
    _write_csv(OUT_DATA / "dedup_dropped.csv", dedup["columns"], dedup["rows"])
    _write_csv(OUT_DATA / "ev_excluded.csv", ev["columns"], ev["rows"])


def _write_csv(path: Path, cols, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerows(rows)


def _write_body_shards(shards: dict) -> None:
    """Write one JS file per article_id hex prefix. Each file augments a global
    `window.__BODIES` object so it can be lazy-loaded via <script src> on file://."""
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    for prefix, recs in shards.items():
        total += len(recs)
        blob = json.dumps(recs, ensure_ascii=False, separators=(",", ":"))
        (SHARD_DIR / f"{prefix}.js").write_text(
            f"window.__BODIES=Object.assign(window.__BODIES||{{}},{blob});",
            encoding="utf-8")
    print(f"- Wrote {len(shards)} body-text shards ({total} articles) to {SHARD_DIR}")


def load_step1_validation() -> dict | None:
    """Load the Step 1 main-frame human-validation set if it exists.

    Returns the parsed JSON ({meta, articles}) or None when the side-car file is
    absent (so the dashboard simply omits the Step 1 view)."""
    if not F_STEP1_VAL.exists():
        warn(f"Step 1 validation set not found ({F_STEP1_VAL}); Step 1 view skipped.")
        return None
    try:
        data = json.loads(F_STEP1_VAL.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        warn(f"Step 1 validation set unreadable ({e}); Step 1 view skipped.")
        return None
    n = len(data.get("articles", []))
    print(f"- Loaded Step 1 validation set: {n} articles")
    return data


def load_step2_validation() -> dict | None:
    """Load the Step 2a subtopic-discovery side-car (the current/new run) if it exists.

    Returns the parsed JSON ({meta, inventory, batch_summary, paragraph_samples}) or
    None when the side-car file is absent (so the dashboard omits the Step 2 view)."""
    if not F_STEP2_VAL.exists():
        warn(f"Step 2 discovery set not found ({F_STEP2_VAL}); Step 2 view skipped.")
        return None
    try:
        data = json.loads(F_STEP2_VAL.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        warn(f"Step 2 discovery set unreadable ({e}); Step 2 view skipped.")
        return None
    n_sub = len((data.get("inventory") or {}).get("subtopics", []))
    n_par = len(data.get("paragraph_samples", []))
    print(f"- Loaded Step 2 discovery set: {n_sub} subtopics, {n_par} sample paragraphs")
    return data


def load_step2_validation_old() -> dict | None:
    """Load the archived OLD-version (gpt-5-nano) side-car for the Step 2 model toggle.

    Optional: returns None if the archived copy is absent (toggle then offers the new
    run only)."""
    if not F_STEP2_VAL_OLD.exists():
        return None
    try:
        data = json.loads(F_STEP2_VAL_OLD.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        warn(f"Step 2 OLD-version side-car unreadable ({e}); toggle shows new run only.")
        return None
    m = data.get("meta", {})
    print(f"- Loaded Step 2 OLD run: extraction={m.get('extraction_model')}")
    return data


def load_step2_ab() -> dict | None:
    """Load the optional Step 2 model-comparison (A/B) artifact if present."""
    if not F_STEP2_AB.exists():
        return None
    try:
        data = json.loads(F_STEP2_AB.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        warn(f"Step 2 model-comparison unreadable ({e}); A/B section skipped.")
        return None
    m = data.get("meta", {})
    print(f"- Loaded Step 2 A/B: {m.get('base_model')} vs {m.get('alt_model')}")
    return data


def load_step2_parent_themes() -> dict | None:
    """Load the Step 2a-4 parent-theme roll-up (new-run overlay) if present."""
    if not F_STEP2_PARENT.exists():
        return None
    try:
        data = json.loads(F_STEP2_PARENT.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        warn(f"Step 2a-4 parent themes unreadable ({e}); section skipped.")
        return None
    print(f"- Loaded Step 2a-4 parent themes: {len(data.get('themes', []))} themes")
    return data


def render_html(payload: dict) -> None:
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    html = (HTML_HEAD
            + f'\n<script id="dashboard-data" type="application/json">{data_json}</script>\n'
            + HTML_BODY
            + f"\n<script>\n{DASHBOARD_JS}\n</script>\n</body></html>")
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"- Wrote {OUT_HTML}  ({OUT_HTML.stat().st_size/1e6:.1f} MB)")


def render_results_html(payload: dict) -> None:
    """Clean, collaborator-facing variant. Same data + JS as index.html, but the nav exposes
    ONLY Step 1 (frame validation) and Step 2a (results summary + paragraph validation).
    The other views remain in the file (so the shared load-time JS doesn't break) but are
    unreachable from the UI; a `__RESULTS_ONLY` flag trims the nav/routing at runtime."""
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    body = HTML_BODY
    body = body.replace(
        "<h1>Electric-Vehicle News Dataset &mdash; Overall Dashboard</h1>",
        "<h1>Electric-Vehicle News &mdash; Step 1 &amp; Step 2a Results</h1>")
    # trimmed top nav: only Step 1 + Step 2a (landing on the results summary)
    body = body.replace(
        '''  <a href="#overview" id="tab-step0" class="navtab">Step 0 &middot; Data Cleaning</a>
  <a href="#step1val" id="tab-step1" class="navtab">Step 1 &middot; Frame Validation</a>
  <a href="#step2sub" id="tab-step2" class="navtab">Step 2a &middot; Subtopic Discovery</a>
  <a href="#lookup" id="tab-lookup" class="navtab">Article lookup &rarr;</a>''',
        '''  <a href="#step1val" id="tab-step1" class="navtab">Step 1 &middot; Frame Validation</a>
  <a href="#step2sum" id="tab-step2" class="navtab">Step 2a &middot; Subtopic Results</a>
  <a href="#lookup" id="tab-lookup" class="navtab">Article lookup &rarr;</a>''')
    # make the Step 2a results summary the initial view (no flash of the Step 0 dashboard)
    body = body.replace('<div id="view-dashboard" class="view active">', '<div id="view-dashboard" class="view">')
    body = body.replace('<div id="view-step2sum" class="view">', '<div id="view-step2sum" class="view active">')
    # drop back-links that point to now-hidden views (the trimmed top nav handles navigation)
    body = body.replace('<div class="backlink"><a href="#step2sub">&larr; Back to Step 2a overview</a></div>', '')
    body = body.replace('<div class="backlink"><a href="#overview">&larr; Back to dashboard</a></div>', '')
    html = (HTML_HEAD
            + f'\n<script id="dashboard-data" type="application/json">{data_json}</script>\n'
            + '<script>window.__RESULTS_ONLY=true;</script>\n'
            + body
            + f"\n<script>\n{DASHBOARD_JS}\n</script>\n</body></html>")
    OUT_RESULTS.write_text(html, encoding="utf-8")
    print(f"- Wrote {OUT_RESULTS}  ({OUT_RESULTS.stat().st_size/1e6:.1f} MB)")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    print("=" * 60)
    print("Building EV-news Overall Dashboard")
    print("=" * 60)
    require_files()

    inv = docx_inventory()

    # Load drop/exclude audits first so the raw pass can tag each article's fate.
    dedup = load_dedup_drops()
    ev, excl_matrix, cross_in_excl = load_ev_exclusions()
    # dropped_id -> (reason, level, kept_id)   [cols: 0,4,5,7]
    dropped_detail = {r[0]: (r[4], r[5], r[7]) for r in dedup["rows"]}
    excluded_ids = {r[0] for r in ev["rows"]}

    overview, _raw_matrix, newspapers, all_articles, raw_ids = load_overview(
        dropped_detail, excluded_ids)
    overview["docx_inventory"] = inv

    filtered_ov = load_filtered_overview()
    sent = sentence_stats()

    # ----- id sets for integrity + matrices ----- #
    print("- Building article_id sets for integrity checks ...")
    dedup_ids = id_set(F_DEDUP)
    filt_ids = id_set(F_FILTERED)
    excl_ids = excluded_ids
    dropped_ids = set(dropped_detail)
    kept_ids = {r[7] for r in dedup["rows"]}
    integ = integrity_checks(raw_ids, dedup_ids, filt_ids, excl_ids,
                             dropped_ids, kept_ids)

    # ----- per-stage newspaper x year matrices (derived, exact) ----- #
    raw_m = {np: dict(zip(YEARS, row)) for np, row in zip(newspapers, overview["matrix_raw"])}
    dropped_m = defaultdict(lambda: defaultdict(int))
    for r in dedup["rows"]:
        np, yr = r[1], r[2]
        if yr in raw_m.get(np, {}):
            dropped_m[np][yr] += 1
    dedup_m = {np: {y: raw_m[np][y] - dropped_m[np].get(y, 0) for y in YEARS}
               for np in newspapers}
    filt_m = {np: {y: dedup_m[np][y] - excl_matrix.get(np, {}).get(y, 0) for y in YEARS}
              for np in newspapers}

    def mat(d):
        return [[d[np][y] for y in YEARS] for np in newspapers]

    n_raw = overview["n_articles"]
    n_dedup = len(dedup_ids)
    n_filt = len(filt_ids)

    funnel = {
        "raw": n_raw,
        "dedup": n_dedup,
        "filtered": n_filt,
        "dropped_dedup": dedup["n"],
        "excluded_ev": ev["n"],
        "sentences": sent.get("total"),
        "sentences_clean": sent.get("kept"),
        "sentences_dropped": sent.get("dropped_lt5"),
        "stages": [
            {"label": "Raw parse", "in": None, "out": n_raw, "dropped": 0,
             "pct_drop": 0.0},
            {"label": "Deduplication", "in": n_raw, "out": n_dedup,
             "dropped": n_raw - n_dedup,
             "pct_drop": round(100 * (n_raw - n_dedup) / n_raw, 1)},
            {"label": "EV relevance filter", "in": n_dedup, "out": n_filt,
             "dropped": n_dedup - n_filt,
             "pct_drop": round(100 * (n_dedup - n_filt) / n_dedup, 1)},
        ],
        "matrix_dedup": mat(dedup_m),
        "matrix_filtered": mat(filt_m),
        "retained_per_newspaper": {
            np: {"raw": sum(raw_m[np].values()),
                 "dedup": sum(dedup_m[np].values()),
                 "filtered": sum(filt_m[np].values())}
            for np in newspapers},
        "rule_distribution": filtered_ov["rule_distribution"],
        "cross_outlet": cross_in_excl + filtered_ov["cross_outlet"],
        "sentence_stats": sent,
    }

    recon = reconcile_report(funnel)

    payload = {
        "generated_at": datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M %Z"),
        "newspapers": newspapers,
        "years": YEARS,
        "overview": overview,
        "funnel": funnel,
        "filtered": filtered_ov,
        "all_articles": all_articles,
        "dedup": dedup,
        "ev": ev,
        "integrity": integ,
        "reconciliation": recon,
        "sentence_hist_png": b64_png(F_SENT_HIST),
        "step1_validation": load_step1_validation(),
        "step2_subtopic": load_step2_validation(),
        "step2_subtopic_old": load_step2_validation_old(),
        "step2_parent_themes": load_step2_parent_themes(),
        "step2_ab": load_step2_ab(),
        "warnings": WARNINGS,
    }

    ensure_vendor()
    write_outputs(payload, dedup, ev, all_articles)
    render_html(payload)
    render_results_html(payload)

    print("=" * 60)
    print(f"Funnel:  raw {n_raw}  ->  dedup {n_dedup}  ->  filtered {n_filt}")
    print(f"Dropped: dedup {dedup['n']}  |  EV-excluded {ev['n']}  |  "
          f"sentences <5w {sent.get('dropped_lt5')}")
    print(f"Integrity: {'ALL PASS' if integ['all_ok'] else 'FAILURES PRESENT'}")
    if recon.get("available"):
        print(f"Report reconciliation: {'ALL MATCH' if recon['all_match'] else 'MISMATCH'}")
    print(f"Warnings: {len(WARNINGS)}")
    print("Done.")


# --------------------------------------------------------------------------- #
# HTML / CSS / JS templates (static; data is injected via the JSON script tag)
# --------------------------------------------------------------------------- #
HTML_HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EV News Dataset - Overall Dashboard</title>
<link rel="stylesheet" href="vendor/simple-datatables.css">
<script src="vendor/plotly.min.js"></script>
<script src="vendor/simple-datatables.js"></script>
<style>
:root{--left:#4C72B0;--right:#C44E52;--center:#7f7f7f;--ink:#1f2933;--muted:#647280;
--line:#e3e8ee;--bg:#f5f7fa;--card:#fff;--accent:#08519C;--good:#2e8b57;--bad:#c0392b;}
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
color:var(--ink);background:var(--bg);line-height:1.5}
header.top{background:linear-gradient(135deg,#0b3d6b,#08519C);color:#fff;padding:28px 32px}
header.top h1{margin:0 0 4px;font-size:24px}
header.top p{margin:0;opacity:.85;font-size:14px}
.navwrap{position:sticky;top:0;z-index:50;box-shadow:0 1px 3px rgba(0,0,0,.04)}
nav.bar{background:#fff;border-bottom:1px solid var(--line);
padding:8px 32px;display:flex;gap:8px 18px;flex-wrap:wrap;font-size:14px}
nav.bar a{color:var(--accent);text-decoration:none;font-weight:500}
nav.bar a:hover{text-decoration:underline}
nav.subbar{display:none;background:#eef3f8;border-bottom:1px solid var(--line);
padding:7px 32px;gap:6px 16px;flex-wrap:wrap;font-size:13px;align-items:center}
nav.subbar.show{display:flex}
nav.subbar a{color:var(--accent);text-decoration:none;font-weight:500}
nav.subbar a:hover{text-decoration:underline}
nav.subbar a.active{font-weight:700;text-decoration:underline}
nav.subbar .subbar-label{color:var(--muted);font-weight:700;font-size:12px;text-transform:uppercase;letter-spacing:.03em;margin-right:2px}
nav.subbar a.navlink-page{margin-left:8px;background:var(--accent);color:#fff !important;padding:3px 10px;border-radius:5px;font-weight:600}
nav.subbar a.navlink-page:hover{opacity:.9;text-decoration:none}
main{max-width:1180px;margin:0 auto;padding:24px 32px 80px}
section{margin:34px 0}
h2{font-size:20px;border-left:4px solid var(--accent);padding-left:10px;margin:0 0 6px}
h3{font-size:16px;color:var(--ink);margin:22px 0 8px}
.lead{color:var(--muted);font-size:14px;margin:0 0 16px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:14px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px}
.kpi .v{font-size:26px;font-weight:700;color:var(--accent)}
.kpi .l{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}
@media(max-width:840px){.grid2,.grid3{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px}
.card h3{margin-top:0}
.chart{width:100%;height:340px}
.chart.tall{height:430px}
.note{font-size:12.5px;color:var(--muted);background:#eef3f8;border-left:3px solid var(--accent);
padding:8px 12px;border-radius:0 6px 6px 0;margin:8px 0}
.badge{display:inline-block;padding:2px 9px;border-radius:20px;font-size:12px;font-weight:600}
.badge.ok{background:#e3f4ea;color:var(--good)}
.badge.bad{background:#fdecea;color:var(--bad)}
table.mini{width:100%;border-collapse:collapse;font-size:13px}
table.mini th,table.mini td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}
table.mini th{color:var(--muted);font-weight:600}
.integrity li{margin:4px 0;font-size:13.5px;list-style:none}
.integrity ul{padding-left:0}
.dl{display:inline-block;margin:6px 10px 6px 0;font-size:13px;background:var(--accent);color:#fff;
padding:6px 12px;border-radius:6px;text-decoration:none}
.dl:hover{opacity:.9}
.tag{display:inline-block;padding:1px 8px;border-radius:4px;font-size:11.5px;font-weight:600;margin:0 2px}
.tag.ret{background:#e3f4ea;color:#2e8b57}
.tag.dup{background:#fdecea;color:#c0392b}
.tag.exc{background:#fff3e0;color:#b9770e}
.controls{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin:6px 0 4px}
.controls label{font-size:12.5px;color:var(--muted);display:flex;flex-direction:column;gap:3px;font-weight:600}
.controls select{font-size:13px;padding:5px 8px;border:1px solid var(--line);border-radius:6px;background:#fff;min-width:170px}
.countpill{background:#eef3f8;color:var(--accent);font-weight:700;font-size:13px;padding:5px 12px;border-radius:20px}
.view{display:none}
.view.active{display:block}
.navtab{background:var(--accent);color:#fff !important;padding:6px 12px;border-radius:6px;font-weight:600}
/* Article lookup is a reference tool — same blue, but pushed to the right of the row */
#tab-lookup{margin-left:auto}
/* ---- Step 1 frame-validation view ---- */
.v1card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:13px 14px;margin:12px 0;
  border-left:4px solid var(--accent)}
.v1head{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap}
.v1head h3{margin:0 0 4px;font-size:15.5px}
.v1meta{font-size:12.5px;color:var(--muted)}
.v1lean{display:inline-block;padding:1px 9px;border-radius:4px;font-size:11.5px;font-weight:700;color:#fff}
.v1lean.Left{background:var(--left)} .v1lean.Right{background:var(--right)}
.v1grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px}
@media(max-width:760px){.v1grid{grid-template-columns:1fr}}
.v1model{border:1px solid var(--line);border-radius:8px;padding:11px;background:#fafbfd}
.v1model.human{background:#fffaf0;border-color:#f0d9a8}
.v1model .mh{font-weight:700;font-size:12.5px;margin:0 0 6px;display:flex;justify-content:space-between;align-items:center}
.v1chip{display:inline-block;background:#e8eef6;color:var(--accent);border-radius:14px;
  padding:2px 10px;font-size:12px;font-weight:600;margin:2px 4px 2px 0}
.v1conf{font-weight:600;color:var(--muted);font-size:12px}
.v1rat{font-size:12.5px;color:var(--ink);margin:7px 0 0;line-height:1.45}
.v1agree{font-size:12px;margin-top:7px}
.v1agree b{color:var(--muted)}
.v1match{display:inline-block;padding:1px 8px;border-radius:10px;font-size:11px;font-weight:700;margin-left:4px}
.v1match.full{background:#e3f4ea;color:var(--good)} .v1match.partial{background:#fff3e0;color:#b9770e}
.v1match.none{background:#fdecea;color:var(--bad)}
/* two-column card: article on the left, labels stacked on the right */
.v1cols{display:grid;grid-template-columns:55fr 45fr;gap:14px;align-items:start}
@media(max-width:880px){.v1cols{grid-template-columns:1fr}}
.v1left{min-width:0}
.v1left h3{margin:0 0 5px;font-size:15.5px;line-height:1.35}
.v1num{display:inline-block;font-size:12px;font-weight:700;color:var(--accent);background:#e8eef6;
  border-radius:14px;padding:2px 11px;margin-bottom:6px}
.v1numdone{color:var(--good);margin-left:4px}
.v1right{display:flex;flex-direction:column;gap:10px;min-width:0;overflow-y:auto;padding-right:3px}
.v1right .v1model{margin:0;flex-shrink:0}
.v1status{display:flex;justify-content:flex-end}
.v1bodyhead{font-size:12px;color:var(--muted);font-weight:700;margin:10px 0 0;text-transform:uppercase;letter-spacing:.03em}
.v1bt{margin-top:6px;font-size:13px;line-height:1.55;max-height:270px;overflow:auto;
  background:#fff;border:1px solid var(--line);border-radius:6px;padding:11px}
.v1bt p{margin:0 0 10px} .v1bt p:last-child{margin-bottom:0}
.v1human-input{font-size:12.5px;color:var(--muted)}
.v1human-input .row{margin:3px 0}
.v1form{display:flex;flex-direction:column;gap:8px}
.v1form .frow{display:flex;gap:8px;flex-wrap:wrap}
.v1form label{display:flex;flex-direction:column;gap:3px;font-size:11.5px;font-weight:700;color:var(--muted);flex:1;min-width:120px}
.v1form select,.v1form input{font-size:13px;padding:5px 7px;border:1px solid #e0c98a;border-radius:6px;
  background:#fff;color:var(--ink);font-weight:400;width:100%}
.v1form input:focus,.v1form select:focus{outline:2px solid var(--accent);outline-offset:-1px;border-color:var(--accent)}
.v1form .agree-live{font-size:12px;color:var(--muted);margin-top:2px;min-height:18px}
.v1form .agree-live .v1match{margin-left:4px}
.v1saved{font-size:11px;color:var(--good);font-weight:700}
.navtab:hover{opacity:.9;text-decoration:none !important}
.navtab.active{background:#0b3d6b}
.navlink.active{font-weight:700;text-decoration:underline}
.backlink{margin-bottom:6px}
.backlink a{color:var(--accent);text-decoration:none;font-weight:600;font-size:14px}
.backlink a:hover{text-decoration:underline}
.lookup-bar{display:flex;gap:10px;align-items:stretch;flex-wrap:wrap;position:relative}
.lookup-bar input{flex:1;min-width:280px;font-size:15px;padding:10px 12px;border:1px solid var(--line);
border-radius:8px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.btn{font-size:14px;font-weight:600;padding:9px 16px;border-radius:8px;border:1px solid var(--line);
background:#fff;color:var(--accent);cursor:pointer}
.btn:hover{background:#eef3f8}
.btn.primary{background:var(--accent);color:#fff;border-color:var(--accent)}
.btn.primary:hover{opacity:.92}
.ac{position:absolute;top:48px;left:0;right:0;z-index:30;background:#fff;border:1px solid var(--line);
border-radius:8px;box-shadow:0 6px 20px rgba(0,0,0,.12);max-height:320px;overflow:auto;display:none}
.ac.open{display:block}
.ac-item{padding:8px 12px;cursor:pointer;border-bottom:1px solid var(--line);font-size:13px}
.ac-item:hover,.ac-item.sel{background:#eef3f8}
.ac-item .id{font-family:ui-monospace,Menlo,monospace;color:var(--accent);font-weight:600}
.ac-item .meta{color:var(--muted);font-size:12px}
.article-card h3.title{font-size:19px;margin:2px 0 4px}
.article-meta{color:var(--muted);font-size:13.5px;margin-bottom:10px}
.article-body{background:#f8fafc;border:1px solid var(--line);border-radius:8px;padding:16px 18px;
font-size:15px;line-height:1.7;white-space:pre-wrap;max-height:60vh;overflow:auto}
.article-body p{margin:0 0 13px;white-space:normal} .article-body p:last-child{margin-bottom:0}
.kv{font-size:13px;color:var(--ink);margin:2px 0}
.kv b{color:var(--muted);font-weight:600}
.stagehd{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap}
.stagehd .drop{color:var(--bad);font-weight:600}
.stagehd .keep{color:var(--good);font-weight:600}
.tablewrap{margin-top:10px}
.datatable-wrapper{font-size:12.5px}
footer{color:var(--muted);font-size:12px;text-align:center;padding:30px}
.warnbox{background:#fff8e6;border:1px solid #f1d99b;border-radius:8px;padding:10px 14px;font-size:13px}
/* ---- Step 2 · subtopic discovery ---- */
.s2-h{margin:26px 0 6px;font-size:17px;scroll-margin-top:104px}
.s2details{border:1px solid var(--line);border-radius:8px;margin:8px 0;background:#fafbfd}
.s2details>summary{cursor:pointer;font-weight:700;font-size:13px;padding:10px 13px}
.s2details pre{margin:0;padding:0 14px 14px;font-size:11.5px;line-height:1.45;white-space:pre-wrap;
  word-break:break-word;color:var(--ink)}
.s2kv{font-size:13px;color:var(--ink);margin:3px 0}.s2kv b{color:var(--muted);font-weight:600}
.s2grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:12px;margin-top:8px}
.s2sub{border:1px solid var(--line);border-radius:10px;padding:12px 13px;background:var(--card)}
.s2sub h4{margin:0 0 4px;font-size:14.5px;line-height:1.3}
.s2sid{font-family:ui-monospace,Menlo,monospace;color:var(--accent);font-weight:700;font-size:12px}
.s2def{font-size:12.5px;color:var(--ink);margin:5px 0;line-height:1.45}
.s2tags{display:flex;gap:6px;flex-wrap:wrap;margin:6px 0}
.s2tag{display:inline-block;background:#eef3f8;color:var(--accent);border-radius:12px;padding:1px 9px;font-size:11px;font-weight:600}
.s2flag{border-radius:12px;padding:1px 9px;font-size:11px;font-weight:700}
.s2flag.ok{background:#e3f4ea;color:var(--good)}.s2flag.too_granular,.s2flag.too_broad{background:#fff3e0;color:#b9770e}
.s2why{font-size:11.5px;color:var(--muted);margin:4px 0 0;font-style:italic}
.s2tbl{border-collapse:collapse;font-size:12.5px;width:100%;min-width:1040px;background:var(--card)}
.s2tbl th{text-align:left;padding:7px 10px;border-bottom:2px solid #ccc;white-space:nowrap;
  position:sticky;top:0;background:#fff;font-size:12px;line-height:1.25}
.s2tbl td{padding:7px 10px;border-bottom:1px solid #eee;vertical-align:top}
.s2tbl tr:hover td{background:#f6f9fc}
.s2tbl .s2sid{font-family:ui-monospace,Menlo,monospace;color:var(--accent);font-weight:700;white-space:nowrap}
.s2tlabel{font-weight:600;min-width:160px}
.s2tdef{min-width:300px;max-width:430px;line-height:1.4;color:var(--ink)}
.s2talias{white-space:nowrap;min-width:90px}
.s2alink{color:var(--accent);cursor:pointer;font-weight:600;white-space:nowrap;user-select:none}
.s2alink:hover{text-decoration:underline}
.s2detrow td{background:#f6f8fb;padding:4px 12px 12px;border-bottom:1px solid #eee}
.s2nb{display:inline-block;background:#f6f8fb;border:1px solid var(--line);border-radius:6px;
  padding:3px 8px;margin:2px 5px 2px 0;font-size:12px;line-height:1.5}
.s2nbsup{color:var(--muted);font-size:11px}
.s2exgrid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media(max-width:880px){.s2exgrid{grid-template-columns:1fr}}
.s2exhd{font-size:11.5px;font-weight:700;color:var(--accent);margin:0 0 4px}
.s2expre{margin:0;background:#f6f8fb;border:1px solid var(--line);border-radius:6px;padding:9px 11px;
  font-size:11px;line-height:1.45;white-space:pre-wrap;word-break:break-word;max-height:380px;overflow:auto}
.s2abex{border-top:1px solid var(--line);padding:9px 0}
.s2abex:first-child{border-top:none}
.s2abtext{font-size:12.5px;color:var(--ink);margin-bottom:5px;line-height:1.45}
.s2abrow{display:flex;align-items:baseline;gap:6px;flex-wrap:wrap;margin:3px 0}
.s2ablab{display:inline-block;min-width:96px;font-size:11px;font-weight:700;color:var(--muted);font-family:ui-monospace,Menlo,monospace}
.s2alist{font-size:12px;line-height:1.8;color:var(--ink)}
.s2alist b{color:var(--accent)}
.s2ex{font-size:11.5px;color:var(--ink);background:#f6f8fb;border-left:3px solid var(--line);padding:4px 8px;margin:5px 0 0;border-radius:0 5px 5px 0}
.s2mark{background:#fff2a8;border-radius:3px;padding:0 2px}
.s2card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:11px 0}
.s2cols{display:grid;grid-template-columns:58fr 42fr;gap:14px;align-items:start}
@media(max-width:880px){.s2cols{grid-template-columns:1fr}}
.s2ptext{font-size:13.5px;line-height:1.6;background:#f8fafc;border:1px solid var(--line);border-radius:8px;padding:11px 13px}
.s2assign{border:1px solid #cfe0d6;background:#f2f9f5;border-radius:8px;padding:10px}
.s2form{border:1px solid #f0d9a8;background:#fffaf0;border-radius:8px;padding:10px;margin-top:9px}
.s2form .frow{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:7px}
.s2form label{font-size:12px;color:var(--muted);font-weight:600;display:flex;flex-direction:column;gap:3px;flex:1;min-width:120px}
.s2form select,.s2form input{font-size:13px;padding:5px 7px;border:1px solid var(--line);border-radius:6px;background:#fff}
.s2saved{color:var(--good);font-size:11px;font-weight:700}
</style>
</head>
<body>
"""

HTML_BODY = """
<header class="top">
  <h1>Electric-Vehicle News Dataset &mdash; Overall Dashboard</h1>
  <p id="subtitle"></p>
</header>
<div class="navwrap">
<nav class="bar">
  <a href="#overview" id="tab-step0" class="navtab">Step 0 &middot; Data Cleaning</a>
  <a href="#step1val" id="tab-step1" class="navtab">Step 1 &middot; Frame Validation</a>
  <a href="#step2sub" id="tab-step2" class="navtab">Step 2a &middot; Subtopic Discovery</a>
  <a href="#lookup" id="tab-lookup" class="navtab">Article lookup &rarr;</a>
</nav>
<nav class="subbar" id="step0-subnav">
  <span class="subbar-label">Step 0 sections:</span>
  <a href="#overview" class="navlink">Overview</a>
  <a href="#integrity" class="navlink">Data integrity</a>
  <a href="#original" class="navlink">1 &middot; Original dataset</a>
  <a href="#funnel" class="navlink">2 &middot; Cleaning funnel</a>
  <a href="#stage1" class="navlink">Stage 1 &middot; Parse</a>
  <a href="#stage2" class="navlink">Stage 2 &middot; Dedup</a>
  <a href="#stage3" class="navlink">Stage 3 &middot; EV filter</a>
  <a href="#stage4" class="navlink">Stage 4-5 &middot; Sentences</a>
  <a href="#analysed" class="navlink">3 &middot; Analysed dataset</a>
  <a href="#methods" class="navlink">Methods</a>
  <a href="#articles" class="navlink navlink-page">Articles by newspaper &rarr;</a>
</nav>
<nav class="subbar" id="step2-subnav">
  <span class="subbar-label">Step 2a sections:</span>
</nav>
</div>
<main>

  <div id="view-dashboard" class="view active">

  <section id="overview">
    <h2>Summary</h2>
    <p class="lead">Key totals across the dataset and the Step&nbsp;0 cleaning pipeline.</p>
    <div class="kpis" id="kpis"></div>
    <div class="card" style="margin-top:18px" id="final-datasets"></div>
  </section>

  <section id="integrity">
    <h2>Data integrity</h2>
    <p class="lead">Article-level reconciliation verified <strong>by <code>article_id</code></strong>
      (not just row counts), so the drop tables below can be trusted.</p>
    <div class="card integrity"><div id="integrity-list"></div></div>
    <div class="card integrity" id="recon-card" style="margin-top:14px"></div>
    <div id="warn-card"></div>
  </section>

  <section id="original">
    <h2>Part 1 &middot; Original dataset overview</h2>
    <p class="lead">Derived from <code>articles_raw.jsonl</code> &mdash; the faithful parse of the
      120 source DOCX files (12 newspapers &times; 10 years). This is the raw input to cleaning.</p>
    <div class="grid2">
      <div class="card"><h3>Articles by newspaper</h3><div id="c_by_np" class="chart"></div></div>
      <div class="card"><h3>Articles by year</h3><div id="c_by_year" class="chart"></div></div>
    </div>
    <div class="card" style="margin-top:18px"><h3>Articles by newspaper &times; year (raw parse)</h3>
      <div id="c_heat" class="chart tall"></div></div>
    <div class="grid3" style="margin-top:18px">
      <div class="card"><h3>By political lean</h3><div id="c_lean" class="chart"></div></div>
      <div class="card"><h3>By outlet family</h3><div id="c_family" class="chart"></div></div>
      <div class="card"><h3>By policy period</h3><div id="c_period" class="chart"></div></div>
    </div>
    <div class="grid2" style="margin-top:18px">
      <div class="card"><h3>Article length (word count)</h3><div id="c_wc" class="chart"></div></div>
      <div class="card"><h3>Metadata completeness</h3><div id="c_meta" class="chart"></div></div>
    </div>
    <div class="card" style="margin-top:18px"><h3>DOCX file inventory</h3>
      <div id="inv-note"></div><div id="inv-table"></div></div>
  </section>

  <section id="funnel">
    <h2>Part 2 &middot; Step 0 cleaning transparency</h2>
    <p class="lead">How many articles are retained or dropped at each stage, and exactly which
      articles were removed.</p>
    <div class="card"><h3>Cleaning funnel</h3><div id="c_funnel" class="chart tall"></div></div>
    <div class="card" style="margin-top:18px"><h3>Per-newspaper retention across stages</h3>
      <div id="c_retain" class="chart tall"></div></div>
  </section>

  <section id="stage1">
    <h2>Stage 1 &middot; Parse DOCX</h2>
    <div class="stagehd"><h3 style="margin:0">Outcome</h3><span id="s1-summary"></span></div>
    <p class="lead">All article blocks are extracted; nothing is dropped here &mdash; quality issues are
      flagged for review.</p>
    <div class="grid2">
      <div class="card"><h3>Parse warnings</h3><div id="c_warn" class="chart"></div></div>
      <div class="card"><h3>Quality flags</h3><div id="c_qc" class="chart"></div></div>
    </div>
  </section>

  <section id="stage2">
    <h2>Stage 2 &middot; Deduplication</h2>
    <div class="stagehd"><h3 style="margin:0">Outcome</h3><span id="s2-summary"></span></div>
    <p class="lead">Within-newspaper exact (Level 1) and near-duplicate (Level 2) articles are removed,
      keeping one representative. Cross-outlet duplicates are flagged, not dropped.</p>
    <div class="grid2">
      <div class="card"><h3>Drops by newspaper</h3><div id="c_dropnp" class="chart"></div></div>
      <div class="card"><h3>Drops by level / reason</h3><div id="c_droplvl" class="chart"></div></div>
    </div>
    <div class="note" style="margin-top:14px">The full, searchable list of every dropped article
      (with the article each duplicate was merged into) now lives in
      <a href="#articles"><strong>Articles by newspaper</strong></a>.</div>
  </section>

  <section id="stage3">
    <h2>Stage 3 &middot; EV relevance filter</h2>
    <div class="stagehd"><h3 style="margin:0">Outcome</h3><span id="s3-summary"></span></div>
    <p class="lead">Articles failing all keyword pass-rules are excluded as off-topic.</p>
    <div class="grid2">
      <div class="card"><h3>Exclusion rate by newspaper</h3><div id="c_exclnp" class="chart"></div></div>
      <div class="card"><h3>Retained: pass-rule distribution</h3><div id="c_rules" class="chart"></div></div>
    </div>
    <div class="note" style="margin-top:14px">The full, searchable list of every excluded article
      (with relevance scores and keyword counts) now lives in
      <a href="#articles"><strong>Articles by newspaper</strong></a>.</div>
  </section>

  <section id="stage4">
    <h2>Stage 4-5 &middot; Sentence tokenisation &amp; cleaning</h2>
    <div class="stagehd"><h3 style="margin:0">Outcome</h3><span id="s4-summary"></span></div>
    <p class="lead">Retained articles are split into sentences; sentences shorter than 5 words are dropped.</p>
    <div class="grid2">
      <div class="card"><h3>Sentence pipeline</h3><div id="c_sent" class="chart"></div></div>
      <div class="card"><h3>Sentences per article</h3><div id="sent-hist"></div></div>
    </div>
  </section>

  <section id="analysed">
    <h2>Part 3 &middot; Analysed dataset overview</h2>
    <p class="lead">The <strong>12,020 EV-relevant articles</strong> that survive all cleaning stages
      (from <code>articles_ev_filtered.jsonl</code>) &mdash; the final corpus used for the frame and
      claim/evidence analysis. Compare with Part&nbsp;1 to see how cleaning reshaped the dataset.</p>
    <div class="kpis" id="kpis3"></div>
    <div class="grid2" style="margin-top:18px">
      <div class="card"><h3>Articles by newspaper</h3><div id="f_by_np" class="chart"></div></div>
      <div class="card"><h3>Articles by year</h3><div id="f_by_year" class="chart"></div></div>
    </div>
    <div class="card" style="margin-top:18px"><h3>Articles by newspaper &times; year (analysed set)</h3>
      <div id="f_heat" class="chart tall"></div></div>
    <div class="grid3" style="margin-top:18px">
      <div class="card"><h3>By political lean</h3><div id="f_lean" class="chart"></div></div>
      <div class="card"><h3>By outlet family</h3><div id="f_family" class="chart"></div></div>
      <div class="card"><h3>By policy period</h3><div id="f_period" class="chart"></div></div>
    </div>
    <div class="card" style="margin-top:18px"><h3>Articles per year by political lean</h3>
      <div id="f_leanyear" class="chart tall"></div></div>
    <div class="grid2" style="margin-top:18px">
      <div class="card"><h3>Article length (word count)</h3><div id="f_wc" class="chart"></div></div>
      <div class="card"><h3>EV relevance score distribution</h3><div id="f_score" class="chart"></div></div>
    </div>
  </section>

  <section id="methods">
    <h2>Methods &amp; drop criteria</h2>
    <div class="card" id="methods-body"></div>
  </section>

  </div><!-- /view-dashboard -->

  <div id="view-articles" class="view">
    <div class="backlink"><a href="#overview">&larr; Back to dashboard</a></div>
    <section id="articles">
      <h2>Articles by newspaper</h2>
      <p class="lead">Browse <strong>every parsed article</strong> filed by each newspaper &mdash; the
        original retained articles together with the ones removed during cleaning. Each article is
        tagged with its final fate: <span class="tag ret">Retained</span>
        <span class="tag dup">Dropped: duplicate</span> <span class="tag exc">Excluded: off-topic</span>.</p>
      <div class="card"><h3>Article fate by newspaper</h3><div id="c_fate" class="chart tall"></div></div>
      <div class="card" style="margin-top:18px">
        <h3>All articles</h3>
        <div class="controls">
          <label>Newspaper
            <select id="flt-np"></select></label>
          <label>Status
            <select id="flt-status"></select></label>
          <span id="all-count" class="countpill"></span>
          <a class="dl" href="data/all_articles.csv" download>Download CSV</a>
        </div>
        <div class="note">Filter by newspaper and status, or use the table search box. The
          <code>detail</code> column explains why a removed article was dropped or excluded.</div>
        <div class="tablewrap"><table id="allTable"></table></div>
      </div>
      <div class="card" style="margin-top:18px">
        <h3>Every dropped article (Stage 2 &mdash; deduplication)</h3>
        <a class="dl" href="data/dedup_dropped.csv" download>Download CSV</a>
        <div class="note">The detailed deduplication audit: each dropped duplicate alongside the
          <code>kept_id</code> / <code>kept_headline</code> it was merged into, with the match
          <code>reason</code>, <code>level</code> and <code>similarity</code>.</div>
        <div class="tablewrap"><table id="dedupTable"></table></div>
      </div>
      <div class="card" style="margin-top:18px">
        <h3>Every excluded article (Stage 3 &mdash; EV relevance filter)</h3>
        <a class="dl" href="data/ev_excluded.csv" download>Download CSV</a>
        <div class="note">All articles removed as off-topic, with their EV
          <code>relevance_score</code> and strong / context keyword counts.</div>
        <div class="tablewrap"><table id="evTable"></table></div>
      </div>
    </section>
  </div><!-- /view-articles -->

  <div id="view-lookup" class="view">
    <div class="backlink"><a href="#overview">&larr; Back to dashboard</a></div>
    <section id="lookup">
      <h2>Article lookup</h2>
      <p class="lead" id="lookup-lead">Type or paste an <code>article_id</code> and press
        <kbd>Enter</kbd> (or click <strong>Show article</strong>) to view the article's full metadata,
        cleaning status, and original body text.</p>
      <div class="card">
        <div class="lookup-bar">
          <input id="lookup-input" type="text" autocomplete="off" spellcheck="false"
                 placeholder="e.g. 2a687dfd2571  (start typing an id or headline for suggestions)">
          <div id="lookup-ac" class="ac"></div>
          <button class="btn primary" id="lookup-go">Show article</button>
          <button class="btn" id="lookup-rand">Random</button>
          <button class="btn" id="lookup-clear">Clear</button>
        </div>
        <div id="lookup-out" style="margin-top:18px">
          <p class="lead" style="margin:0"><em>No article selected. Type an <code>article_id</code>
            above or click <strong>Random</strong>.</em></p>
        </div>
      </div>
    </section>
  </div><!-- /view-lookup -->

  <div id="view-step1val" class="view">
    <div class="backlink"><a href="#overview">&larr; Back to dashboard</a></div>
    <section id="step1val">
      <h2>Step 1 &middot; Main-frame human validation</h2>
      <p class="lead" id="v1-lead">A lean-balanced sample of articles, each shown with both model verdicts
        (<code>gpt-5-nano</code> and <code>gpt-5.4</code>, article-level) so a human coder can read the
        article and assign gold labels. This turns Step 1a's model-vs-model agreement check into a true
        accuracy check against human judgement.</p>
      <div class="card">
        <div class="controls">
          <label>Lean
            <select id="v1-lean"><option value="">All</option><option>Left</option><option>Right</option></select></label>
          <label>Model agreement
            <select id="v1-agree">
              <option value="">All</option>
              <option value="full">nano = 5.4 (full match)</option>
              <option value="partial">partial overlap</option>
              <option value="none">disagree (no overlap)</option>
            </select></label>
          <span id="v1-count" class="countpill"></span>
          <span id="v1-progress" class="countpill" style="background:#fff3e0;color:#b9770e"></span>
          <button class="btn primary" id="v1-dl-csv" type="button">Download CSV (my labels)</button>
          <button class="btn" id="v1-clear" type="button">Clear my labels</button>
        </div>
        <div class="note">Type your gold labels directly in each card below &mdash; they save in this
          browser automatically and survive a reload. Click <strong>Download CSV (my labels)</strong> to
          export a CSV with your typed labels filled in. The model verdicts are read-only; the
          <span class="v1match full">match</span> chips compare the two models' frame sets and are not a
          correctness judgement &mdash; your human label is the gold standard. <em>Agreement vs each model
          is derived automatically from your chosen frames.</em></div>
      </div>
      <div id="v1-list"></div>
    </section>
  </div><!-- /view-step1val -->

  <div id="view-step2sub" class="view">
    <div class="backlink"><a href="#overview">&larr; Back to dashboard</a></div>
    <section id="step2sub">
      <h2>Step 2a &middot; Subtopic Discovery</h2>
      <p class="lead" id="s2-lead">An <strong>inductively discovered</strong> inventory of EV subtopics,
        coded at the <strong>paragraph</strong> level. Balanced batches of articles are open-coded by the
        extraction model (<code>gpt-5.4-nano</code> in the current run); the free-text labels are consolidated
        into a stable canonical codebook by <code>gpt-5.4</code>, iterating until saturation. <em>Scope: this
        is discovery on a sampled corpus &mdash; not full-corpus classification (that is Step&nbsp;2b).</em></p>
      <div id="s2-modeltoggle" class="s2toggle"></div>
      <h3 class="s2-h" id="s2sec-method">Method &amp; prompts</h3>
      <div id="s2-method"></div>
      <h3 class="s2-h" id="s2sec-examples">Worked example &mdash; input &rarr; output for each step</h3>
      <div id="s2-examples"></div>
      <h3 class="s2-h" id="s2sec-cost">Cost per step (list-price estimate)</h3>
      <div id="s2-cost"></div>
      <h3 class="s2-h" id="s2sec-sat">Saturation</h3>
      <div class="card"><div id="s2-satplot" style="height:300px"></div><div id="s2-batchtbl"></div></div>
      <h3 class="s2-h" id="s2sec-newbatch">What was newly discovered in each batch</h3>
      <div class="card" id="s2-newbatch"></div>
      <h3 class="s2-h" id="s2sec-inv">Discovered subtopic inventory</h3>
      <div id="s2-inv"></div>
      <div id="s2-audit"></div>
      <h3 class="s2-h" id="s2sec-parent">Step 2a-4 &middot; Manual subtopic review &amp; parent-theme grouping</h3>
      <div id="s2-parent"></div>
      <div id="s2-ab"></div>
      <h3 class="s2-h" id="s2sec-val">Paragraph validation</h3>
      <div class="card">
        <div class="note" style="margin:0 0 10px">The paragraph-by-paragraph human review (judge whether the
          <code>gpt-5.4-nano</code> (new version) subtopic assignments are sensible) lives on its own page so it
          doesn't make this overview scroll forever. <span id="s2-valcount"></span></div>
        <a class="btn primary" href="#step2val">Open paragraph validation &rarr;</a>
      </div>
    </section>
  </div><!-- /view-step2sub -->

  <div id="view-step2val" class="view">
    <div class="backlink"><a href="#step2sub">&larr; Back to Step 2a overview</a></div>
    <section id="step2val">
      <h2>Step 2a &middot; Paragraph validation</h2>
      <p class="lead">Every card shows a paragraph with the subtopic(s) the
        <code>gpt-5.4-nano</code> (new version) extraction assigned, the <b>parent theme(s)</b> those roll
        up to, and the verbatim <span class="s2mark">evidence span</span> that supported them. Record your
        own labels in two sections &mdash; <b>subtopics</b> and <b>parent themes</b> (primary + up to two
        optional each) &mdash; plus notes. Labels auto-save in this browser.</p>
      <div class="card">
        <div class="controls">
          <label>Lean
            <select id="s2-lean"><option value="">All</option><option>Left</option><option>Right</option></select></label>
          <label>Subtopic <select id="s2-sub"><option value="">All</option></select></label>
          <span id="s2-count" class="countpill"></span>
          <span id="s2-progress" class="countpill" style="background:#fff3e0;color:#b9770e"></span>
          <button class="btn primary" id="s2-dl-csv" type="button">Download CSV (my labels)</button>
          <button class="btn" id="s2-clear" type="button">Clear my labels</button>
        </div>
      </div>
      <div id="s2-list"></div>
    </section>
  </div><!-- /view-step2val -->

  <div id="view-step2sum" class="view">
    <div class="backlink"><a href="#step2sub">&larr; Back to Step 2a overview</a></div>
    <section id="step2sum">
      <h2>Step 2a &middot; Results summary</h2>
      <h3 class="s2-h" id="s2sum-sec-parent">Step 2a-4 &middot; Manual subtopic review &amp; parent-theme grouping</h3>
      <div id="s2sum-parent"></div>
      <h3 class="s2-h" id="s2sum-sec-inv">Subtopic Details (identified from LLMs)</h3>
      <div id="s2sum-inv"></div>
    </section>
  </div><!-- /view-step2sum -->

</main>
<footer id="footer"></footer>
"""

DASHBOARD_JS = r"""
const D = JSON.parse(document.getElementById('dashboard-data').textContent);
const LEAN = {Left:'#4C72B0',Right:'#C44E52',Center:'#7f7f7f',Centre:'#7f7f7f',Unknown:'#b0b0b0'};
const PERIODS = ['#9ECAE1','#6BAED6','#3182BD','#08519C','#08306b'];
const PLOT_CFG = {displayModeBar:false, responsive:true};
const BASE_LAYOUT = {margin:{t:10,r:10,b:50,l:55}, font:{size:12,color:'#1f2933'},
  paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)'};
const fmt = n => (n==null?'-':n.toLocaleString());
function L(extra){return Object.assign({}, BASE_LAYOUT, extra||{});}
const has = el => document.getElementById(el);
function plot(id,traces,layout){ if(has(id)) Plotly.newPlot(id,traces,L(layout),PLOT_CFG); }

/* ---------- subtitle + KPIs ---------- */
document.getElementById('subtitle').textContent =
  `${D.newspapers.length} newspapers · ${D.years[0]}–${D.years[D.years.length-1]} · generated ${D.generated_at}`;

const f = D.funnel, ov = D.overview, ss = f.sentence_stats||{};
const kpis = [
  ['Newspapers', D.newspapers.length],
  ['Years', `${D.years[0]}–${D.years[D.years.length-1]}`],
  ['Raw articles', fmt(f.raw)],
  ['After dedup', fmt(f.dedup)],
  ['Analysed articles', fmt(f.filtered)],
  ['Sentences (clean)', fmt(ss.kept)],
];
document.getElementById('kpis').innerHTML = kpis.map(k=>
  `<div class="kpi"><div class="v">${k[1]}</div><div class="l">${k[0]}</div></div>`).join('');

/* final datasets for analysis */
document.getElementById('final-datasets').innerHTML = `
  <h3 style="margin-top:0">Final datasets for analysis</h3>
  <div class="kv"><b>Article-level analysis</b> &rarr; <code>00_Data/cleaned_dataset/articles_ev_filtered.parquet</code> (${fmt(f.filtered)} articles)</div>
  <div class="kv"><b>Sentence-level analysis</b> &rarr; <code>00_Data/cleaned_dataset/sentences_ev_cleaned.jsonl</code> (${fmt(ss.kept)} sentences)</div>
  <div class="note">Use <code>00_Data/cleaned_dataset/sentences_ev_filtered.jsonl</code> (${fmt(ss.total)} sentences) only if you
    specifically want the pre-cleaning tokenisation (before the &lt;5-word sentence drop).</div>`;

/* ---------- integrity ---------- */
const ig = D.integrity;
document.getElementById('integrity-list').innerHTML =
  `<p><strong>Overall: </strong><span class="badge ${ig.all_ok?'ok':'bad'}">${ig.all_ok?'ALL CHECKS PASS':'FAILURES PRESENT'}</span></p>`+
  '<ul>'+ig.checks.map(c=>`<li><span class="badge ${c.ok?'ok':'bad'}">${c.ok?'PASS':'FAIL'}</span> ${c.name} &mdash; <span style="color:#647280">${c.detail}</span></li>`).join('')+'</ul>';

const rc = D.reconciliation;
if(rc && rc.available){
  let rows = rc.rows.map(r=>`<tr><td>${r.metric}</td><td>${fmt(r.report)}</td><td>${fmt(r.computed)}</td>`+
    `<td><span class="badge ${r.match===false?'bad':'ok'}">${r.match===null?'n/a':(r.match?'match':'MISMATCH')}</span></td></tr>`).join('');
  document.getElementById('recon-card').innerHTML =
    `<h3 style="margin-top:0">Reconciliation vs step0_report.txt <span style="font-weight:400;color:#647280;font-size:13px">(check only &mdash; the report is never the data source)</span></h3>`+
    `<table class="mini"><tr><th>Metric</th><th>Report</th><th>Computed</th><th></th></tr>${rows}</table>`;
}
if(D.warnings && D.warnings.length){
  document.getElementById('warn-card').innerHTML =
    `<div class="warnbox" style="margin-top:14px"><strong>${D.warnings.length} build warning(s):</strong><ul style="margin:6px 0 0">`+
    D.warnings.map(w=>`<li>${w}</li>`).join('')+'</ul></div>';
}

/* ---------- Part 1: overview charts ---------- */
const nps = ov.newspapers;
plot('c_by_np',[{type:'bar',orientation:'h',
  y:nps.slice().reverse(), x:nps.slice().reverse().map(n=>ov.by_newspaper[n]),
  marker:{color:'#3182BD'}}],{margin:{t:10,r:10,b:40,l:130}});

plot('c_by_year',[{type:'bar',x:D.years, y:D.years.map(y=>ov.by_year[String(y)]||0),
  marker:{color:'#08519C'}}]);

plot('c_heat',[{type:'heatmap',z:ov.matrix_raw,x:D.years,y:nps,
  colorscale:'Blues',hovertemplate:'%{y} %{x}: %{z}<extra></extra>'}],
  {margin:{t:10,r:10,b:40,l:130}});

(function(){const k=Object.keys(ov.by_lean);
  plot('c_lean',[{type:'pie',labels:k,values:k.map(x=>ov.by_lean[x]),hole:.5,
    marker:{colors:k.map(x=>LEAN[x]||'#999')}}],{margin:{t:10,r:10,b:10,l:10}});})();

(function(){const k=Object.keys(ov.by_outlet_family);
  plot('c_family',[{type:'bar',orientation:'h',y:k.slice().reverse(),
    x:k.slice().reverse().map(x=>ov.by_outlet_family[x]),marker:{color:'#6BAED6'}}],
    {margin:{t:10,r:10,b:40,l:120}});})();

(function(){const k=Object.keys(ov.by_period);
  plot('c_period',[{type:'bar',x:k,y:k.map(x=>ov.by_period[x]),
    marker:{color:k.map((_,i)=>PERIODS[i%PERIODS.length])}}]);})();

(function(){const k=Object.keys(ov.word_count_buckets);
  if(k.length) plot('c_wc',[{type:'bar',x:k,y:k.map(x=>ov.word_count_buckets[x]),
    marker:{color:'#3182BD'}}]);
  else has('c_wc').innerHTML='<div class="note">word_count field unavailable.</div>';})();

(function(){const m=ov.metadata_completeness, k=Object.keys(m);
  if(k.length) plot('c_meta',[{type:'bar',orientation:'h',y:k.slice().reverse(),
    x:k.slice().reverse().map(x=>m[x]),marker:{color:'#55A868'},
    text:k.slice().reverse().map(x=>m[x]+'%'),textposition:'auto'}],
    {xaxis:{range:[0,100],ticksuffix:'%'},margin:{t:10,r:10,b:40,l:90}});
  else has('c_meta').innerHTML='<div class="note">metadata fields unavailable.</div>';})();

/* DOCX inventory table */
(function(){const inv=ov.docx_inventory; const el=document.getElementById('inv-table');
  if(!inv||!inv.available){el.innerHTML='<div class="note">DOCX directory not available.</div>';return;}
  document.getElementById('inv-note').innerHTML =
    `<div class="note">${inv.total_files} files · ${inv.total_mb} MB`+
    (inv.missing_cells.length?` · <strong>${inv.missing_cells.length} missing newspaper×year cell(s)</strong>`:` · complete 12×10 grid`)+`</div>`;
  let h='<table class="mini"><tr><th>Newspaper</th>'+inv.years.map(y=>`<th>${y}</th>`).join('')+'<th>Total</th></tr>';
  inv.newspapers.forEach((np,i)=>{const row=inv.matrix[i];const t=row.reduce((a,b)=>a+b,0);
    h+=`<tr><td>${np}</td>`+row.map(v=>`<td>${v}</td>`).join('')+`<td><strong>${t}</strong></td></tr>`;});
  h+='</table>'; el.innerHTML=h;})();

/* ---------- Part 3: analysed dataset (12,020 retained) ---------- */
(function(){const F=D.filtered; if(!F) return;
  const fnps=F.newspapers;
  const right=F.by_lean.Right||0, left=F.by_lean.Left||0;
  const k3=[['Analysed articles',fmt(F.n)],['Left',fmt(left)],['Right',fmt(right)],
    ['Newspapers',fnps.length],['% of raw retained',(100*F.n/ov.n_articles).toFixed(1)+'%']];
  const e=document.getElementById('kpis3');
  if(e) e.innerHTML=k3.map(k=>`<div class="kpi"><div class="v">${k[1]}</div><div class="l">${k[0]}</div></div>`).join('');
  plot('f_by_np',[{type:'bar',orientation:'h',y:fnps.slice().reverse(),
    x:fnps.slice().reverse().map(n=>F.by_newspaper[n]),marker:{color:'#08519C'}}],{margin:{t:10,r:10,b:40,l:130}});
  plot('f_by_year',[{type:'bar',x:F.years,y:F.years.map(y=>F.by_year[String(y)]||0),marker:{color:'#3182BD'}}]);
  plot('f_heat',[{type:'heatmap',z:F.matrix,x:F.years,y:fnps,colorscale:'Blues',
    hovertemplate:'%{y} %{x}: %{z}<extra></extra>'}],{margin:{t:10,r:10,b:40,l:130}});
  (function(){const kk=Object.keys(F.by_lean);
    plot('f_lean',[{type:'pie',labels:kk,values:kk.map(x=>F.by_lean[x]),hole:.5,
      marker:{colors:kk.map(x=>LEAN[x]||'#999')}}],{margin:{t:10,r:10,b:10,l:10}});})();
  (function(){const kk=Object.keys(F.by_outlet_family);
    plot('f_family',[{type:'bar',orientation:'h',y:kk.slice().reverse(),
      x:kk.slice().reverse().map(x=>F.by_outlet_family[x]),marker:{color:'#6BAED6'}}],{margin:{t:10,r:10,b:40,l:120}});})();
  (function(){const kk=Object.keys(F.by_period);
    plot('f_period',[{type:'bar',x:kk,y:kk.map(x=>F.by_period[x]),
      marker:{color:kk.map((_,i)=>PERIODS[i%PERIODS.length])}}]);})();
  (function(){const ly=F.lean_by_year;
    plot('f_leanyear',Object.keys(ly).map(L=>({type:'bar',name:L,x:F.years,y:ly[L],marker:{color:LEAN[L]||'#999'}})),
      {barmode:'stack',legend:{orientation:'h',y:1.12},margin:{t:30,r:10,b:50,l:55}});})();
  (function(){const kk=Object.keys(F.word_count_buckets);
    plot('f_wc',[{type:'bar',x:kk,y:kk.map(x=>F.word_count_buckets[x]),marker:{color:'#3182BD'}}]);})();
  (function(){const kk=Object.keys(F.score_buckets);
    plot('f_score',[{type:'bar',x:kk,y:kk.map(x=>F.score_buckets[x]),marker:{color:'#55A868'}}]);})();
})();

/* ---------- Part 2: funnel ---------- */
plot('c_funnel',[{type:'funnel',y:['Raw parse','After dedup','After EV filter'],
  x:[f.raw,f.dedup,f.filtered],
  textinfo:'value+percent initial',marker:{color:['#9ECAE1','#3182BD','#08519C']}}],
  {margin:{t:10,r:10,b:30,l:110}});

(function(){const r=f.retained_per_newspaper;
  plot('c_retain',[
   {type:'bar',name:'Raw',x:nps,y:nps.map(n=>r[n].raw),marker:{color:'#cfe2f3'}},
   {type:'bar',name:'After dedup',x:nps,y:nps.map(n=>r[n].dedup),marker:{color:'#6BAED6'}},
   {type:'bar',name:'After filter',x:nps,y:nps.map(n=>r[n].filtered),marker:{color:'#08519C'}},
  ],{barmode:'group',legend:{orientation:'h',y:1.12},margin:{t:30,r:10,b:110,l:55},
     xaxis:{tickangle:-40}});})();

/* ---------- Stage 1 ---------- */
document.getElementById('s1-summary').innerHTML =
  `<span class="keep">${fmt(f.raw)} articles parsed</span> &middot; 0 dropped &middot; `+
  `${fmt(ov.too_short)} flagged too-short &middot; ${fmt(ov.has_body_false)} without body`;
(function(){const w=ov.parse_warnings, k=Object.keys(w);
  if(k.length) plot('c_warn',[{type:'bar',orientation:'h',y:k.slice().reverse(),
    x:k.slice().reverse().map(x=>w[x]),marker:{color:'#C44E52'}}],{margin:{t:10,r:10,b:40,l:170}});
  else has('c_warn').innerHTML='<div class="note">No parse warnings recorded.</div>';})();
plot('c_qc',[{type:'bar',x:['too_short','no body'],y:[ov.too_short,ov.has_body_false],
  marker:{color:['#dd8452','#937860']}}]);

/* ---------- Stage 2 ---------- */
document.getElementById('s2-summary').innerHTML =
  `<span class="drop">−${fmt(f.dropped_dedup)} dropped</span> &middot; `+
  `<span class="keep">${fmt(f.dedup)} kept</span> &middot; ${fmt(f.cross_outlet)} cross-outlet flagged`;
(function(){const b=D.dedup.by_newspaper, k=Object.keys(b);
  plot('c_dropnp',[{type:'bar',orientation:'h',y:k.slice().reverse(),
    x:k.slice().reverse().map(x=>b[x]),marker:{color:'#C44E52'}}],{margin:{t:10,r:10,b:40,l:130}});})();
(function(){const lv=D.dedup.by_level, k=Object.keys(lv);
  plot('c_droplvl',[{type:'bar',x:k,y:k.map(x=>lv[x]),marker:{color:'#dd8452'}}]);})();

/* ---------- Stage 3 ---------- */
document.getElementById('s3-summary').innerHTML =
  `<span class="drop">−${fmt(f.excluded_ev)} excluded`+
  ` (${(100*f.excluded_ev/f.dedup).toFixed(1)}%)</span> &middot; `+
  `<span class="keep">${fmt(f.filtered)} retained</span>`;
(function(){const ex=D.ev.by_newspaper;
  // exclusion RATE per newspaper = excluded / (excluded + retained-after-filter)
  const ret = f.retained_per_newspaper;
  const k = nps.filter(n=>ex[n]!==undefined || ret[n]);
  const rate = k.map(n=>{const e=ex[n]||0; const tot=e+(ret[n]?ret[n].filtered:0); return tot? +(100*e/tot).toFixed(1):0;});
  plot('c_exclnp',[{type:'bar',orientation:'h',y:k.slice().reverse(),
    x:rate.slice().reverse(),marker:{color:'#C44E52'},
    text:rate.slice().reverse().map(v=>v+'%'),textposition:'auto'}],
    {xaxis:{ticksuffix:'%'},margin:{t:10,r:10,b:40,l:130}});})();
(function(){const rd=(f.rule_distribution&&f.rule_distribution.rules)||{}; const k=Object.keys(rd);
  if(k.length) plot('c_rules',[{type:'bar',orientation:'h',y:k.slice().reverse(),
    x:k.slice().reverse().map(x=>rd[x]),marker:{color:'#55A868'}}],{margin:{t:10,r:10,b:40,l:170}});
  else has('c_rules').innerHTML='<div class="note">ev_relevance_rule field unavailable.</div>';})();

/* ---------- Stage 4-5 ---------- */
if(ss.available){
  document.getElementById('s4-summary').innerHTML =
    `${fmt(ss.total)} sentences &rarr; <span class="keep">${fmt(ss.kept)} kept</span> &middot; `+
    `<span class="drop">−${fmt(ss.dropped_lt5)} (&lt;5 words)</span> &middot; ${ss.ev_pct}% contain an EV keyword`;
  plot('c_sent',[{type:'bar',x:['Tokenised','Kept (≥5 words)','Dropped (<5 words)','With EV keyword'],
    y:[ss.total,ss.kept,ss.dropped_lt5,ss.ev_keyword],
    marker:{color:['#9ECAE1','#08519C','#C44E52','#55A868']}}]);
} else {
  document.getElementById('s4-summary').innerHTML='<span class="note">Sentence parquet unavailable.</span>';
}
(function(){const el=document.getElementById('sent-hist');
  if(D.sentence_hist_png) el.innerHTML=`<img src="${D.sentence_hist_png}" style="max-width:100%;border-radius:6px">`;
  else el.innerHTML='<div class="note">Histogram image not found.</div>';})();

/* ---------- drill-down tables ---------- */
function makeTable(id, cols, rows){
  const el=document.getElementById(id); if(!el) return;
  if(typeof simpleDatatables==='undefined'){
    // graceful degradation: plain HTML table (first 200 rows)
    let h='<thead><tr>'+cols.map(c=>`<th>${c}</th>`).join('')+'</tr></thead><tbody>';
    rows.slice(0,200).forEach(r=>{h+='<tr>'+r.map(v=>`<td>${v==null?'':v}</td>`).join('')+'</tr>';});
    el.innerHTML=h+'</tbody>';
    el.insertAdjacentHTML('beforebegin','<div class="note">Interactive table library missing &mdash; showing first 200 rows only.</div>');
    return;
  }
  new simpleDatatables.DataTable(el,{
    data:{headings:cols, data:rows.map(r=>r.map(v=>v==null?'':String(v)))},
    perPage:25, perPageSelect:[10,25,50,100], searchable:true, sortable:true,
    labels:DT_LABELS
  });
}
const DT_LABELS={placeholder:'Search...',perPage:'per page',
  noRows:'No matching articles',noResults:'No articles match your search',
  info:'Showing {start}–{end} of {rows}'};

/* ---------- Articles by newspaper (deferred until the tab is opened) ---------- */
const STATUS_COLORS = {'Retained':'#55A868','Dropped: duplicate':'#C44E52','Excluded: off-topic':'#dd8452'};
let articlesRendered=false;
function renderArticles(){
  const aa=D.all_articles; if(!aa) return;
  if(articlesRendered){ if(has('c_fate')) Plotly.Plots.resize(document.getElementById('c_fate')); return; }
  articlesRendered=true;

  // fate-by-newspaper stacked chart
  const sb=aa.status_by_newspaper, sts=aa.statuses;
  plot('c_fate', sts.map(s=>({type:'bar',name:s,x:nps,y:nps.map(n=>sb[n]?sb[n][s]:0),
    marker:{color:STATUS_COLORS[s]||'#888'}})),
    {barmode:'stack',legend:{orientation:'h',y:1.12},margin:{t:30,r:10,b:110,l:55},xaxis:{tickangle:-40}});

  // moved Stage-2 deduplication drop table + Stage-3 EV-excluded table
  makeTable('dedupTable', D.dedup.columns, D.dedup.rows);
  makeTable('evTable', D.ev.columns, D.ev.rows);

  // master all-articles table with newspaper + status filters
  const cols=aa.columns, rows=aa.rows;
  const npSel=document.getElementById('flt-np'), stSel=document.getElementById('flt-status');
  const npi=cols.indexOf('newspaper'), sti=cols.indexOf('status');
  npSel.innerHTML='<option value="__all">All newspapers</option>'+
    D.newspapers.map(n=>`<option>${n}</option>`).join('');
  stSel.innerHTML='<option value="__all">All statuses</option>'+
    aa.statuses.map(s=>`<option>${s}</option>`).join('');
  let dt=null;
  function renderTable(){
    const np=npSel.value, st=stSel.value;
    let r=rows;
    if(np!=='__all') r=r.filter(x=>x[npi]===np);
    if(st!=='__all') r=r.filter(x=>x[sti]===st);
    document.getElementById('all-count').textContent=r.length.toLocaleString()+' articles';
    const el=document.getElementById('allTable');
    if(dt){dt.destroy();}
    el.innerHTML='';
    if(typeof simpleDatatables==='undefined'){
      let h='<thead><tr>'+cols.map(c=>`<th>${c}</th>`).join('')+'</tr></thead><tbody>';
      r.slice(0,200).forEach(row=>{h+='<tr>'+row.map(v=>`<td>${v==null?'':v}</td>`).join('')+'</tr>';});
      el.innerHTML=h+'</tbody>'; return;
    }
    dt=new simpleDatatables.DataTable(el,{
      data:{headings:cols, data:r.map(x=>x.map(v=>v==null?'':String(v)))},
      perPage:25, perPageSelect:[10,25,50,100], searchable:true, sortable:true, labels:DT_LABELS});
  }
  npSel.addEventListener('change',renderTable);
  stSel.addEventListener('change',renderTable);
  renderTable();
}

/* ---------- Article lookup (full body text, lazy-loaded shards) ---------- */
function esc(s){return String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
const SHARD_LOADED={};
function loadShard(hex){
  if(SHARD_LOADED[hex]) return SHARD_LOADED[hex];
  SHARD_LOADED[hex]=new Promise((resolve,reject)=>{
    const sc=document.createElement('script');
    sc.src='data/bodies/'+hex+'.js';
    sc.onload=()=>resolve(); sc.onerror=()=>reject(new Error('shard '+hex+'.js not found'));
    document.head.appendChild(sc);
  });
  return SHARD_LOADED[hex];
}
let lookupReady=false, ALL_INDEX=null;
const STATUS_TAG={'Retained':'ret','Dropped: duplicate':'dup','Excluded: off-topic':'exc'};
function renderLookup(){
  if(lookupReady) return; lookupReady=true;
  const aa=D.all_articles; if(!aa){ return; }
  const c={}; aa.columns.forEach((k,i)=>c[k]=i);
  ALL_INDEX={};
  aa.rows.forEach(r=>{ALL_INDEX[r[c.article_id]]={id:r[c.article_id],newspaper:r[c.newspaper],
    year:r[c.year],date:r[c.date],headline:r[c.headline],word_count:r[c.word_count],
    status:r[c.status],detail:r[c.detail]};});
  const ids=Object.keys(ALL_INDEX);
  const lead=document.getElementById('lookup-lead');
  lead.innerHTML+=` <strong>All ${ids.length.toLocaleString()} parsed articles are searchable.</strong>`;

  const input=document.getElementById('lookup-input'), ac=document.getElementById('lookup-ac'),
        out=document.getElementById('lookup-out');

  function show(id){
    id=(id||'').trim();
    if(input.value!==id) input.value=id;
    ac.classList.remove('open');
    if(!id){ return; }
    const row=ALL_INDEX[id];
    if(!row){ out.innerHTML=`<div class="note">No article with id <code>${esc(id)}</code> in this dataset.</div>`; return; }
    out.innerHTML='<p class="lead" style="margin:0"><em>Loading article body…</em></p>';
    loadShard(id[0].toLowerCase()).then(()=>{
      const rec=(window.__BODIES||{})[id]||{};
      const tagcls=STATUS_TAG[row.status]||'ret';
      const leanTxt=rec.l?` (${rec.l}-leaning)`:'';
      out.innerHTML=`<div class="article-card">
        <h3 class="title" style="color:var(--accent)">Article ${esc(id)}</h3>
        <h3 class="title">${esc(row.headline)||'<em>(no headline)</em>'}</h3>
        <div class="article-meta">${esc(row.date)} &middot; ${esc(row.newspaper)}${esc(leanTxt)}
          &middot; <span class="tag ${tagcls}">${esc(row.status)}</span></div>
        <div class="kv"><b>article_id:</b> ${esc(id)} &nbsp; <b>word count:</b> ${esc(row.word_count)}
          ${rec.a?` &nbsp; <b>author:</b> ${esc(rec.a)}`:''}${rec.s?` &nbsp; <b>section:</b> ${esc(rec.s)}`:''}</div>
        ${row.detail?`<div class="kv"><b>cleaning note:</b> ${esc(row.detail)}</div>`:''}
        ${rec.hi?`<p style="font-style:italic;color:#444;margin:10px 0 0">${esc(rec.hi)}</p>`:''}
        <h3 style="margin:16px 0 6px">Original article text</h3>
        <div class="article-body">${(rec.p&&rec.p.length)
          ? rec.p.map(p=>`<p>${esc(p)}</p>`).join('')
          : (esc(rec.b)||'<em>(no body text captured for this article)</em>')}</div>
      </div>`;
    }).catch(e=>{ out.innerHTML=`<div class="note">Could not load the article body (${esc(e.message)}).
      Body shards live in <code>data/bodies/</code>; rebuild with build_dashboard.py if missing.</div>`; });
  }

  // lightweight autocomplete (id prefix or headline substring), max 15 hits
  let acItems=[], acSel=-1;
  function buildAC(q){
    q=q.trim().toLowerCase();
    if(!q){ ac.classList.remove('open'); return; }
    const hits=[];
    for(let i=0;i<ids.length && hits.length<15;i++){
      const id=ids[i], r=ALL_INDEX[id];
      if(id.toLowerCase().startsWith(q) || (r.headline||'').toLowerCase().includes(q)) hits.push(r);
    }
    acItems=hits; acSel=-1;
    if(!hits.length){ ac.classList.remove('open'); return; }
    ac.innerHTML=hits.map((r,i)=>`<div class="ac-item" data-i="${i}">
      <span class="id">${esc(r.id)}</span> &middot; <span class="meta">${esc(r.newspaper)} ${esc(r.year)} &middot; ${esc((r.headline||'').slice(0,90))}</span></div>`).join('');
    ac.classList.add('open');
    ac.querySelectorAll('.ac-item').forEach(el=>el.addEventListener('mousedown',ev=>{
      ev.preventDefault(); input.value=acItems[+el.dataset.i].id; show(input.value);}));
  }
  window.__lookupShow=show;  // enables #lookup=<id> deep links
  input.addEventListener('input',()=>buildAC(input.value));
  input.addEventListener('focus',()=>{ if(input.value) buildAC(input.value); });
  input.addEventListener('keydown',e=>{
    if(e.key==='Enter'){ e.preventDefault();
      if(acSel>=0 && acItems[acSel]){ input.value=acItems[acSel].id; } show(input.value); }
    else if(e.key==='ArrowDown'||e.key==='ArrowUp'){ e.preventDefault();
      if(!acItems.length) return;
      acSel=(acSel+(e.key==='ArrowDown'?1:-1)+acItems.length)%acItems.length;
      ac.querySelectorAll('.ac-item').forEach((el,i)=>el.classList.toggle('sel',i===acSel));
    } else if(e.key==='Escape'){ ac.classList.remove('open'); }
  });
  document.addEventListener('click',e=>{ if(!e.target.closest('.lookup-bar')) ac.classList.remove('open'); });
  document.getElementById('lookup-go').addEventListener('click',()=>show(input.value));
  document.getElementById('lookup-rand').addEventListener('click',()=>{
    const id=ids[Math.floor(Math.random()*ids.length)]; input.value=id; show(id); });
  document.getElementById('lookup-clear').addEventListener('click',()=>{
    input.value=''; ac.classList.remove('open');
    out.innerHTML='<p class="lead" style="margin:0"><em>No article selected. Type an <code>article_id</code> above or click <strong>Random</strong>.</em></p>';
    input.focus(); });
}

/* ---------- Step 1 · main-frame human validation ---------- */
function v1MatchClass(a,b){
  const A=new Set(a||[]), B=new Set(b||[]);
  if(!A.size||!B.size) return 'none';
  let inter=0; A.forEach(x=>{ if(B.has(x)) inter++; });
  if(inter===0) return 'none';
  if(A.size===B.size && inter===A.size) return 'full';
  return 'partial';
}
function v1Chips(frames){
  if(!frames||!frames.length) return '<span class="note" style="padding:2px 6px">—</span>';
  return frames.map(f=>`<span class="v1chip">${esc(f)}</span>`).join('');
}
function v1ModelCard(title, frames, conf, rationale){
  return `<div class="v1model">
    <div class="mh"><span>${esc(title)}</span>${conf!=null?`<span class="v1conf">conf ${(+conf).toFixed(2)}</span>`:''}</div>
    <div>${v1Chips(frames)}</div>
    ${rationale?`<p class="v1rat">${esc(rationale)}</p>`:''}
  </div>`;
}

/* --- in-browser labelling state (persisted to localStorage) --- */
const V1KEY='ev_step1_labels_v1';
const V1COLS=['article_id','lean','newspaper','year','date','headline',
  'nano_frames','nano_confidence','nano_rationale',
  'gpt54_frames','gpt54_confidence','gpt54_rationale',
  'human_frame_1','human_frame_2','human_confidence',
  'human_agrees_with_nano','human_agrees_with_gpt54','human_notes','body_text'];
let V1LABELS={}, V1BYID={}, V1FRAMES=[], V1DATA=null;
const V1AGREE={full:{word:'agree',cls:'full'},partial:{word:'partial',cls:'partial'},none:{word:'differ',cls:'none'}};
const V1AGREE_CSV={full:'yes',partial:'partial',none:'no'};
function v1LoadStore(){ try{ return JSON.parse(localStorage.getItem(V1KEY)||'{}')||{}; }catch(e){ return {}; } }
function v1Persist(){ try{ localStorage.setItem(V1KEY, JSON.stringify(V1LABELS)); }catch(e){} }
function v1Labelled(id){ const s=V1LABELS[id]; return !!(s && s.human_frame_1); }
function v1FrameOptions(sel, includeNone){
  let o=`<option value="">${includeNone?'(none)':'— select —'}</option>`;
  V1FRAMES.forEach(f=>{ o+=`<option value="${esc(f)}"${f===sel?' selected':''}>${esc(f)}</option>`; });
  return o;
}
function v1UpdateAgree(id){
  const el=document.getElementById('v1-agree-'+id); if(!el) return;
  const a=V1BYID[id], st=V1LABELS[id]||{};
  const hf=[st.human_frame_1,st.human_frame_2].filter(Boolean);
  if(!hf.length){ el.innerHTML='<span style="color:var(--muted)">Pick a dominant frame to record your gold label.</span>'; return; }
  const an=V1AGREE[v1MatchClass(hf,a.nano_frames)], ag=V1AGREE[v1MatchClass(hf,a.gpt54_frames)];
  el.innerHTML=`Your label: <b>${hf.map(esc).join(', ')}</b> &nbsp;·&nbsp; vs nano `+
    `<span class="v1match ${an.cls}">${an.word}</span> &nbsp; vs 5.4 <span class="v1match ${ag.cls}">${ag.word}</span>`;
}
function v1UpdateProgress(){
  const el=document.getElementById('v1-progress'); if(!el||!V1DATA) return;
  const n=V1DATA.articles.filter(a=>v1Labelled(a.article_id)).length;
  el.textContent=`${n}/${V1DATA.articles.length} labelled`;
}
/* cap each card's right column to the left column's height so the two columns
   are the same height; the right column scrolls internally when it overflows.
   Disabled in the single-column (narrow) layout. */
function v1MatchHeights(){
  const host=document.getElementById('v1-list'); if(!host) return;
  const wide=window.matchMedia('(min-width:881px)').matches;
  host.querySelectorAll('.v1cols').forEach(cols=>{
    const L=cols.querySelector('.v1left'), R=cols.querySelector('.v1right');
    if(!L||!R) return;
    R.style.maxHeight = wide ? L.offsetHeight+'px' : '';
  });
}
window.v1Set=function(id,field,val){
  const o=V1LABELS[id]||(V1LABELS[id]={});
  if(val==='' || val==null) delete o[field]; else o[field]=val;
  if(!Object.keys(o).length) delete V1LABELS[id];
  v1Persist(); v1UpdateAgree(id); v1UpdateProgress();
  const nd=document.getElementById('v1-num-'+id); if(nd) nd.textContent=v1Labelled(id)?' ✓ labelled':'';
  const sv=document.getElementById('v1-saved-'+id);
  if(sv){ sv.textContent='saved ✓'; setTimeout(()=>{ if(sv) sv.textContent=''; },1100); }
};
function v1RowFor(a){
  const st=V1LABELS[a.article_id]||{};
  const hf=[st.human_frame_1,st.human_frame_2].filter(Boolean);
  const an=hf.length? V1AGREE_CSV[v1MatchClass(hf,a.nano_frames)] : '';
  const ag=hf.length? V1AGREE_CSV[v1MatchClass(hf,a.gpt54_frames)] : '';
  return {article_id:a.article_id,lean:a.lean,newspaper:a.newspaper,year:a.year,date:a.date,headline:a.headline,
    nano_frames:(a.nano_frames||[]).join(' | '),nano_confidence:a.nano_confidence,nano_rationale:a.nano_rationale,
    gpt54_frames:(a.gpt54_frames||[]).join(' | '),gpt54_confidence:a.gpt54_confidence,gpt54_rationale:a.gpt54_rationale,
    human_frame_1:st.human_frame_1||'',human_frame_2:st.human_frame_2||'',human_confidence:st.human_confidence||'',
    human_agrees_with_nano:an,human_agrees_with_gpt54:ag,human_notes:st.human_notes||'',body_text:a.body_text||''};
}
function v1Cell(s){ s=String(s==null?'':s); return /[",\n\r]/.test(s)?'"'+s.replace(/"/g,'""')+'"':s; }
function v1Save(name,text,mime){
  const url=URL.createObjectURL(new Blob([text],{type:mime}));
  const a=document.createElement('a'); a.href=url; a.download=name; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function v1DownloadCSV(){
  const BOM=String.fromCharCode(0xFEFF);  // helps Excel detect UTF-8
  const lines=[V1COLS.join(',')];
  V1DATA.articles.forEach(a=>{ const r=v1RowFor(a); lines.push(V1COLS.map(c=>v1Cell(r[c])).join(',')); });
  v1Save('step1_main_frame_validation_labelled.csv',BOM+lines.join('\r\n'),'text/csv;charset=utf-8');
}
let __v1Wired=false;
function renderStep1Val(){
  const host=document.getElementById('v1-list');
  const V=D.step1_validation;
  if(!V || !V.articles || !V.articles.length){
    host.innerHTML='<div class="note">No Step 1 validation set found. Build it with '+
      '<code>step1_identify_main_frame/step1a_main_frame_classification_accuracy_check/t6_build_human_validation_set.py</code> '+
      'then rebuild this dashboard.</div>';
    document.getElementById('v1-count').textContent='';
    return;
  }
  const leanSel=document.getElementById('v1-lean'), agreeSel=document.getElementById('v1-agree');
  function draw(){
    const lf=leanSel.value, af=agreeSel.value;
    const rows=V.articles.filter(a=>{
      if(lf && a.lean!==lf) return false;
      if(af && v1MatchClass(a.nano_frames,a.gpt54_frames)!==af) return false;
      return true;
    });
    document.getElementById('v1-count').textContent=`${rows.length} of ${V.articles.length} articles`;
    host.innerHTML = rows.map(a=>{
      const id=a.article_id, st=V1LABELS[id]||{};
      const m=v1MatchClass(a.nano_frames,a.gpt54_frames);
      const mlabel={full:'models agree',partial:'partial overlap',none:'models disagree'}[m];
      const humanCard=`<div class="v1model human">
        <div class="mh"><span>Human label (gold)</span><span class="v1saved" id="v1-saved-${id}"></span></div>
        <div class="v1form">
          <div class="frow">
            <label>Dominant frame
              <select onchange="v1Set('${id}','human_frame_1',this.value)">${v1FrameOptions(st.human_frame_1,false)}</select></label>
            <label>2nd frame (optional)
              <select onchange="v1Set('${id}','human_frame_2',this.value)">${v1FrameOptions(st.human_frame_2,true)}</select></label>
          </div>
          <div class="frow">
            <label style="max-width:130px">Confidence (0–1)
              <input type="number" min="0" max="1" step="0.05" value="${esc(st.human_confidence||'')}"
                onchange="v1Set('${id}','human_confidence',this.value)"></label>
            <label style="flex:2">Notes
              <input type="text" value="${esc(st.human_notes||'')}" placeholder="optional"
                oninput="v1Set('${id}','human_notes',this.value)"></label>
          </div>
          <div class="agree-live" id="v1-agree-${id}"></div>
        </div>
      </div>`;
      const bodyHtml=(a.paragraphs&&a.paragraphs.length)
        ? a.paragraphs.map(p=>`<p>${esc(p)}</p>`).join('')
        : `<p>${esc(a.body_text||'(body unavailable)')}</p>`;
      return `<div class="v1card">
        <div class="v1cols">
          <div class="v1left">
            <div class="v1num">Article ${V.articles.indexOf(a)+1} / ${V.articles.length}<span class="v1numdone" id="v1-num-${id}">${v1Labelled(id)?' ✓ labelled':''}</span></div>
            <h3>${esc(a.headline||'(no headline)')}</h3>
            <div class="v1meta"><span class="v1lean ${esc(a.lean)}">${esc(a.lean)}</span>
              &nbsp;${esc(a.newspaper||'')} · ${esc(a.year||'')} · ${esc(a.date||'')}
              · <code>${esc(id)}</code></div>
            <div class="v1bodyhead">Article text</div>
            <div class="v1bt">${bodyHtml}</div>
          </div>
          <div class="v1right">
            <div class="v1status"><span class="v1match ${m}">${mlabel}</span></div>
            ${humanCard}
            ${v1ModelCard('gpt-5.4', a.gpt54_frames, a.gpt54_confidence, a.gpt54_rationale)}
            ${v1ModelCard('gpt-5-nano', a.nano_frames, a.nano_confidence, a.nano_rationale)}
            <div class="v1model"><div class="mh"><span>nano vs 5.4 frame sets</span></div>
              <div class="v1rat">nano: ${(a.nano_frames||[]).map(esc).join(', ')||'—'}<br>5.4: ${(a.gpt54_frames||[]).map(esc).join(', ')||'—'}</div>
            </div>
          </div>
        </div>
      </div>`;
    }).join('') || '<div class="note">No articles match the current filters.</div>';
    rows.forEach(a=>v1UpdateAgree(a.article_id));
    requestAnimationFrame(v1MatchHeights);
  }
  if(!__v1Wired){
    // one-time state init
    V1DATA=V; V1FRAMES=(V.meta&&V.meta.frame_names)||[];
    V.articles.forEach(a=>{ V1BYID[a.article_id]=a; });
    V1LABELS=v1LoadStore();
    // seed from any labels already baked into the dataset (e.g. regenerated from a filled CSV)
    V.articles.forEach(a=>{
      if(!V1LABELS[a.article_id] && (a.human_frame_1||a.human_frame_2||a.human_confidence||a.human_notes)){
        const o={}; ['human_frame_1','human_frame_2','human_confidence','human_notes'].forEach(k=>{ if(a[k]) o[k]=a[k]; });
        if(Object.keys(o).length) V1LABELS[a.article_id]=o;
      }
    });
    leanSel.addEventListener('change',draw); agreeSel.addEventListener('change',draw);
    let __v1rz; window.addEventListener('resize',()=>{ clearTimeout(__v1rz); __v1rz=setTimeout(v1MatchHeights,120); });
    document.getElementById('v1-dl-csv').addEventListener('click',v1DownloadCSV);
    document.getElementById('v1-clear').addEventListener('click',()=>{
      if(!confirm('Clear ALL your typed labels for these articles? This cannot be undone.')) return;
      V1LABELS={}; v1Persist(); draw(); v1UpdateProgress();
    });
    if(V1FRAMES.length){
      document.getElementById('v1-lead').innerHTML +=
        `<br><span class="note" style="display:inline-block;margin-top:8px">Valid frames: ${V1FRAMES.map(esc).join(' · ')}</span>`;
    }
    __v1Wired=true;
  }
  draw(); v1UpdateProgress();
}

/* ---------- Step 2 · subtopic discovery ---------- */
const S2KEY='ev_step2_labels_v2';
let S2DATA=null, S2LABELS={}, S2SUBS=[], __s2Wired=false;
let S2THEMES=[], S2SUB2THEME={}, S2THEME_LABEL={};
/* Overview model-run toggle: 'new' = gpt-5.4-nano run (D.step2_subtopic),
   'old' = archived gpt-5-nano run (D.step2_subtopic_old). The paragraph-validation
   page always follows the new run (S2DATA). */
let S2OVVER='new';
function s2OvData(){ return (S2OVVER==='old' && D.step2_subtopic_old) ? D.step2_subtopic_old : D.step2_subtopic; }
window.s2SetOvVer=function(v){ S2OVVER=(v==='old'&&D.step2_subtopic_old)?'old':'new'; renderStep2Sub(); };
function s2RenderModelToggle(){
  const host=document.getElementById('s2-modeltoggle'); if(!host) return;
  const newM=((D.step2_subtopic&&D.step2_subtopic.meta)||{}).extraction_model||'gpt-5.4-nano';
  if(!D.step2_subtopic_old){ host.innerHTML=`<div class="note" style="margin:2px 0 10px">Model run: <b>${esc(newM)}</b> (current)</div>`; return; }
  const oldM=((D.step2_subtopic_old.meta)||{}).extraction_model||'gpt-5-nano';
  const btn=(v,lab)=>`<button onclick="s2SetOvVer('${v}')" style="border:1px solid ${S2OVVER===v?'#2b6cb0':'#cbd5e0'};background:${S2OVVER===v?'#2b6cb0':'#fff'};color:${S2OVVER===v?'#fff':'#2d3748'};padding:5px 12px;border-radius:6px;cursor:pointer;font-size:13px;font-weight:${S2OVVER===v?'700':'500'}">${esc(lab)}</button>`;
  host.innerHTML=`<div style="display:flex;align-items:center;gap:8px;margin:2px 0 12px;flex-wrap:wrap">`+
    `<span style="font-weight:700;font-size:13px">Model run:</span>`+
    btn('new',`${newM} (new version)`)+
    btn('old',`${oldM} (old version)`)+
    `<span class="note" style="margin-left:4px">Overview below reflects the selected run; the paragraph-validation page always shows the new run.</span>`+
    `</div>`;
}
function s2LoadStore(){ try{ return JSON.parse(localStorage.getItem(S2KEY)||'{}')||{}; }catch(e){ return {}; } }
function s2Persist(){ try{ localStorage.setItem(S2KEY, JSON.stringify(S2LABELS)); }catch(e){} }
function s2Labelled(pid){ const s=S2LABELS[pid]; return !!(s && (s.human_subtopic_1 || s.human_theme_1)); }
function s2Pid(s){ return s.article_id+'#'+s.paragraph_index; }
function s2Highlight(text, spans){
  let html=esc(text||'');
  (spans||[]).forEach(sp=>{ if(!sp) return; const e=esc(sp);
    if(html.indexOf(e)>=0) html=html.split(e).join('<mark class="s2mark">'+e+'</mark>'); });
  return html;
}
function s2SubOptions(sel){
  let o='<option value="">— select —</option>';
  S2SUBS.forEach(e=>{ const lab=e.subtopic_id+' · '+e.label;
    o+=`<option value="${esc(e.subtopic_id)}"${e.subtopic_id===sel?' selected':''}>${esc(lab)}</option>`; });
  o+='<option value="__none__"'+(sel==='__none__'?' selected':'')+'>(none / off-topic)</option>';
  return o;
}
function s2Progress(){
  const el=document.getElementById('s2-progress'); if(!el||!S2DATA) return;
  const n=S2DATA.paragraph_samples.filter(s=>s2Labelled(s2Pid(s))).length;
  el.textContent=`${n}/${S2DATA.paragraph_samples.length} reviewed`;
}
window.s2ToggleAlias=function(id){
  const d=document.getElementById('s2det-'+id), k=document.getElementById('s2alk-'+id);
  if(!d) return;
  const open=d.style.display==='none';
  d.style.display=open?'table-row':'none';
  if(k) k.innerHTML=k.innerHTML.replace(open?'▸':'▾', open?'▾':'▸');
};
window.s2Set=function(pid,field,val){
  const o=S2LABELS[pid]||(S2LABELS[pid]={});
  if(val==='' || val==null) delete o[field]; else o[field]=val;
  if(!Object.keys(o).length) delete S2LABELS[pid];
  s2Persist(); s2Progress();
  const sv=document.getElementById('s2-saved-'+pid);
  if(sv){ sv.textContent='saved ✓'; setTimeout(()=>{ if(sv) sv.textContent=''; },1100); }
};
const S2COLS=['article_id','paragraph_index','lean','newspaper','year','headline','paragraph_text',
  'assigned_subtopic_labels','assigned_parent_themes','raw_subtopics',
  'human_subtopic_1','human_subtopic_2','human_subtopic_3',
  'human_theme_1','human_theme_2','human_theme_3','human_notes'];
function s2DownloadCSV(){
  const BOM=String.fromCharCode(0xFEFF);
  const lines=[S2COLS.join(',')];
  const tl=id=>S2THEME_LABEL[id]||id||'';
  S2DATA.paragraph_samples.forEach(s=>{ const st=S2LABELS[s2Pid(s)]||{};
    const r={...s, assigned_subtopic_labels:(s.assigned_subtopic_labels||[]).join(' | '),
      assigned_parent_themes:s2ThemesFor(s.assigned_subtopic_ids).join(' | '),
      human_subtopic_1:st.human_subtopic_1||'',human_subtopic_2:st.human_subtopic_2||'',human_subtopic_3:st.human_subtopic_3||'',
      human_theme_1:tl(st.human_theme_1),human_theme_2:tl(st.human_theme_2),human_theme_3:tl(st.human_theme_3),
      human_notes:st.human_notes||''};
    lines.push(S2COLS.map(c=>v1Cell(r[c])).join(',')); });
  v1Save('step2_subtopic_validation_labelled.csv',BOM+lines.join('\r\n'),'text/csv;charset=utf-8');
}
function s2RenderMethod(M){
  const host=document.getElementById('s2-method'); if(!host) return;
  host.innerHTML=`<div class="card">
    <div class="s2kv"><b>Extraction model:</b> <code>${esc(M.extraction_model||'')}</code>
      &nbsp;·&nbsp; <b>Consolidation model:</b> <code>${esc(M.consolidation_model||'')}</code></div>
    <div class="s2kv"><b>Batch design:</b> ${esc(M.batch_design||'')}</div>
    <div class="s2kv"><b>Stopping rule:</b> ${esc(M.stopping_rule||'')}</div>
    <div class="s2kv"><b>Scope:</b> ${esc(M.scope||'')}</div>
    <details class="s2details"><summary>Exact extraction prompt &mdash; Step 2a-1 (${esc(M.extraction_model||'')})</summary><pre>${esc(M.extraction_prompt||'')}</pre></details>
    <details class="s2details"><summary>Exact consolidation prompt &mdash; Step 2a-2 (${esc(M.consolidation_model||'')})</summary><pre>${esc(M.consolidation_prompt||'')}</pre></details>
    <details class="s2details"><summary>Exact final-remap prompt &mdash; Step 2a-3 (${esc(M.consolidation_model||'')})</summary><pre>${esc(M.final_remap_prompt||'')}</pre></details>
  </div>`;
}
function s2RenderSaturation(bs){
  const tbl=document.getElementById('s2-batchtbl');
  if(!bs||!bs.length){ if(tbl) tbl.innerHTML='<div class="note">No batch summary.</div>'; return; }
  if(typeof Plotly!=='undefined'){
    Plotly.newPlot('s2-satplot',[{
      x:bs.map(b=>b.batch), y:bs.map(b=>b.cumulative_canonical),
      type:'scatter',mode:'lines+markers',line:{color:'#2b6cb0'},name:'cumulative subtopics'
    },{
      x:bs.map(b=>b.batch), y:bs.map(b=>b.n_new_meaningful_canonical),
      type:'bar',marker:{color:'#cbd9ea'},name:'new this batch',yaxis:'y'
    }],{
      margin:{t:10,r:10,b:40,l:40},xaxis:{title:'batch',dtick:1},
      yaxis:{title:'subtopics'},legend:{orientation:'h',y:1.12},height:300
    },{displayModeBar:false,responsive:true});
  }
  const cols=['batch','batch_n_articles','batch_n_paragraphs','batch_n_ev_paragraphs','n_distinct_raw_labels',
    'n_new_meaningful_canonical','cumulative_canonical','n_articles_capped','n_evidence_span_drops','stopped'];
  let h='<div class="tablewrap" style="overflow:auto"><table style="border-collapse:collapse;font-size:12.5px;width:100%">'+
    '<tr>'+cols.map(c=>`<th style="text-align:left;padding:5px 9px;border-bottom:2px solid #ccc">${c}</th>`).join('')+'</tr>';
  bs.forEach(b=>{ h+='<tr>'+cols.map(c=>`<td style="padding:4px 9px;border-bottom:1px solid #eee">${esc(String(b[c]))}</td>`).join('')+'</tr>'; });
  h+='</table></div>'; tbl.innerHTML=h;
}
function s2RenderAB(ab){
  const host=document.getElementById('s2-ab'); if(!host) return;
  if(!ab||!ab.meta){ host.innerHTML=''; return; }
  const m=ab.meta, B=m.base_model, A=m.alt_model;
  let h=`<h3 class="s2-h" id="s2sec-ab">Model comparison &mdash; A/B test (${esc(B)} vs ${esc(A)})</h3>`+
    `<div class="card"><div class="note" style="margin-bottom:6px">Batch ${m.batch}, same ${m.n_paragraphs} paragraphs. `+
    `Extraction model swapped; everything else identical. <b>ev_related agreement ${m.ev_agreement_pct}%</b>. `+
    `Raw-label vocab overlap is low by exact match (Jaccard ${m.vocab_jaccard}) because the two models <em>phrase</em> `+
    `labels differently &mdash; the consolidation step absorbs that, so the meaningful row is the last one.</div>`+
    `<div class="tablewrap" style="overflow:auto"><table class="s2tbl" style="min-width:560px"><thead><tr>`+
    `<th>Metric</th><th>${esc(B)}</th><th>${esc(A)}</th><th>&Delta;</th></tr></thead><tbody>`;
  ab.metrics.forEach(r=>{
    const d=(typeof r.alt==='number'&&typeof r.base==='number')?(r.alt-r.base):'';
    const dstr=d===''?'':(d>0?'+'+d:''+d);
    const last=r.metric.indexOf('Canonical')===0;
    h+=`<tr${last?' style="font-weight:700;border-top:2px solid #ccc"':''}>`+
       `<td class="s2tlabel">${esc(r.metric)}</td>`+
       `<td style="text-align:right">${esc(String(r.base))}</td>`+
       `<td style="text-align:right">${esc(String(r.alt))}</td>`+
       `<td style="text-align:right;color:var(--muted)">${esc(dstr)}</td></tr>`;
  });
  h+=`</tbody></table></div></div>`;
  // example categories
  const CATS=[
    ['stricter',`${A} returned <b>no subtopic</b> where ${B} labelled one (stricter / higher precision)`],
    ['richer',`${A} produced <b>more / more granular</b> labels`],
    ['different',`Both labelled, but with <b>different framing/wording</b>`],
    ['agreement',`Both <b>agree</b> (overlapping labels)`],
  ];
  CATS.forEach(([key,desc])=>{
    const items=(ab.examples&&ab.examples[key])||[];
    if(!items.length) return;
    h+=`<details class="s2details"><summary>${desc} &nbsp;<span style="font-weight:400;color:var(--muted)">(${items.length} examples)</span></summary><div style="padding:0 14px 12px">`;
    items.forEach(ex=>{
      h+=`<div class="s2abex"><div class="s2abtext">¶ <code>${esc(ex.pid)}</code> &mdash; ${esc(ex.text)}…</div>`+
         `<div class="s2abrow"><span class="s2ablab">${esc(B)}</span> ${ex.base.length?ex.base.map(x=>`<span class="s2tag">${esc(x)}</span>`).join(''):'<span class="note">(none)</span>'}</div>`+
         `<div class="s2abrow"><span class="s2ablab">${esc(A)}</span> ${ex.alt.length?ex.alt.map(x=>`<span class="s2tag">${esc(x)}</span>`).join(''):'<span class="note">(none)</span>'}</div></div>`;
    });
    h+=`</div></details>`;
  });
  host.innerHTML=h;
}
function s2RenderCost(cs){
  const host=document.getElementById('s2-cost'); if(!host) return;
  if(!cs||!cs.rows){ host.innerHTML='<div class="note">No cost data.</div>'; return; }
  const n=x=>(+x).toLocaleString();
  const usd=x=>'$'+(Math.abs(+x)<1?(+x).toFixed(4):(+x).toFixed(2));
  const head=['Step','Model','Calls','Input tok','Output tok','Input $','Output $','Total $'];
  let h='<div class="card"><div class="note" style="margin-bottom:6px">'+esc(cs.note||'')+'</div>'+
    '<div class="tablewrap" style="overflow:auto"><table class="s2tbl" style="min-width:720px"><thead><tr>'+
    head.map(c=>`<th>${c}</th>`).join('')+'</tr></thead><tbody>';
  const row=(r,bold)=>`<tr${bold?' style="border-top:2px solid #ccc;font-weight:700"':''}>`+
    `<td class="s2tlabel">${esc(r.stage||r.label)}</td><td>${r.model?`<code>${esc(r.model)}</code>`:''}</td>`+
    `<td style="text-align:right">${n(r.calls)}</td><td style="text-align:right">${n(r.input_tokens)}</td>`+
    `<td style="text-align:right">${n(r.output_tokens)}</td><td style="text-align:right">${usd(r.input_usd)}</td>`+
    `<td style="text-align:right">${usd(r.output_usd)}</td>`+
    `<td style="text-align:right;font-weight:700">${usd(r.total_usd)}</td></tr>`;
  cs.rows.forEach(r=>{ h+=row(r,false); });
  h+=row(Object.assign({stage:'TOTAL',model:''},cs.total),true);
  h+='</tbody></table></div></div>'; host.innerHTML=h;
}
function s2RenderExamples(ex){
  const host=document.getElementById('s2-examples'); if(!host) return;
  if(!ex||!ex.length){ host.innerHTML='<div class="note">No worked examples available.</div>'; return; }
  host.innerHTML='<div class="note" style="margin-bottom:6px">A real call from each stage &mdash; the '+
    '<b>output</b> is the exact cached model response; the <b>input</b> is trimmed for readability '+
    '(paragraph/label counts reduced).</div>'+
    ex.map((e,i)=>`<details class="s2details"${i===0?' open':''}>`+
      `<summary>${esc(e.step)} <span style="font-weight:400;color:var(--muted)">&mdash; ${esc(e.model)}</span></summary>`+
      `<div style="padding:0 14px 12px">`+
        `<div class="note" style="margin:0 0 8px">${esc(e.note)}</div>`+
        `<div class="s2exgrid">`+
          `<div><div class="s2exhd">&#9656; INPUT (sent to the model)</div><pre class="s2expre">${esc(e.input)}</pre></div>`+
          `<div><div class="s2exhd">&#9662; OUTPUT (model response)</div><pre class="s2expre">${esc(e.output)}</pre></div>`+
        `</div></div></details>`).join('');
}
function s2RenderNewByBatch(nb){
  const host=document.getElementById('s2-newbatch'); if(!host) return;
  if(!nb||!nb.length){ host.innerHTML='<div class="note">No per-batch data.</div>'; return; }
  let h='<div class="note" style="margin-bottom:6px">Which subtopics entered the codebook for the '+
    'first time in each batch (with paragraphs supporting them at first sighting). Batch 0 seeds most '+
    'of the inventory; later batches add only niche/long-tail topics &mdash; the discovery saturates.</div>';
  h+='<div class="tablewrap" style="overflow:auto"><table class="s2tbl" style="min-width:680px"><thead><tr>'+
     '<th>Batch</th><th># new</th><th>Newly discovered subtopics '+
     '<span style="font-weight:400;color:var(--muted)">(id &middot; label &middot; first-seen support)</span></th>'+
     '</tr></thead><tbody>';
  nb.forEach(b=>{
    const cells=(b.new&&b.new.length)
      ? b.new.map(x=>`<span class="s2nb"><span class="s2sid">${esc(x.id)}</span> ${esc(x.label)}`+
          ` <span class="s2nbsup">${x.n_supporting}p</span></span>`).join('')
      : '<span class="note">— nothing new</span>';
    h+=`<tr><td style="text-align:center;font-weight:700">${b.batch}</td>`+
       `<td style="text-align:center">${b.n_new}</td><td>${cells}</td></tr>`;
  });
  h+='</tbody></table></div>'; host.innerHTML=h;
}
function s2DistTags(d){ return Object.keys(d||{}).map(k=>`<span class="s2tag">${esc(k)}: ${d[k]}</span>`).join(''); }
function s2RenderInventory(inv, hostId, pfx, bare){
  hostId=hostId||'s2-inv'; pfx=pfx||'';
  const host=document.getElementById(hostId); if(!host) return;
  const subs=(inv&&inv.subtopics)||[];
  const P=['P1','P2','P3','P4'];
  const pd=d=>P.map(p=>(d&&d[p])||0).join(' / ');
  const ld=d=>`L ${(d&&d.Left)||0} · R ${(d&&d.Right)||0}`;
  const head=bare
    ? ['ID','Subtopic','Paras','Articles','First seen<br>(batch)','Lean (L·R)','Periods<br>(P1·P2·P3·P4)','Definition','Aliases']
    : ['ID','Subtopic','Flag','Paras','Articles','First seen<br>(batch)','Lean (L·R)','Periods<br>(P1·P2·P3·P4)','Definition','Aliases'];
  let h=`<div class="note" style="margin-bottom:6px">`+
    (bare ? '' : `${subs.length} subtopics
    (target ${inv.target_range?inv.target_range.join('–'):'10–20'}) · status:
    <b>${esc(inv.status||'provisional_auto')}</b> &nbsp;·&nbsp;`)+
    `<span style="color:var(--muted)">click a <em>"N aliases"</em> link to expand its full list below the row</span></div>`;
  h+='<div class="tablewrap" style="overflow:auto"><table class="s2tbl"><thead><tr>'+
    head.map(c=>`<th>${c}</th>`).join('')+'</tr></thead><tbody>';
  subs.forEach(e=>{
    const al=(e.aliases||[]), sid=esc(e.subtopic_id);
    h+='<tr>'+
      `<td class="s2sid">${sid}</td>`+
      `<td class="s2tlabel">${esc(e.label)}</td>`+
      (bare?'':`<td><span class="s2flag ${esc(e.granularity_flag||'ok')}">${esc(e.granularity_flag||'ok')}</span></td>`)+
      `<td style="text-align:right">${e.n_paragraphs}</td>`+
      `<td style="text-align:right">${e.n_articles}</td>`+
      `<td style="text-align:center">${e.first_seen_batch}</td>`+
      `<td style="white-space:nowrap">${ld(e.lean_distribution)}</td>`+
      `<td style="white-space:nowrap">${pd(e.period_distribution)}</td>`+
      `<td class="s2tdef">${esc(e.definition||'')}${e.why_not_existing?`<div class="s2why">why distinct: ${esc(e.why_not_existing)}</div>`:''}</td>`+
      `<td class="s2talias">`+
        (al.length
          ? `<span class="s2alink" id="s2alk-${pfx}${sid}" onclick="s2ToggleAlias('${pfx}${sid}')">${al.length} aliases &#9656;</span>`
          : '<span class="note">—</span>')+
      `</td>`+
    '</tr>';
    if(al.length){
      h+=`<tr class="s2detrow" id="s2det-${pfx}${sid}" style="display:none"><td colspan="${head.length}">`+
         `<div class="s2alist"><b>${sid} — ${al.length} aliases:</b> ${al.map(esc).join('  ·  ')}</div></td></tr>`;
    }
  });
  h+='</tbody></table></div>'; host.innerHTML=h;
}
function s2RenderAudit(V){
  const host=document.getElementById('s2-audit'); if(!host) return;
  const cl=V.change_log||[], nr=V.needs_review_labels||[];
  let h='';
  if(cl.length){
    h+=`<details class="s2details"><summary>Inventory change log (${cl.length} events: rename / merge / split / …)</summary><pre>`+
      cl.map(r=>`b${r.batch} ${r.change_type} ${r.subtopic_id}`+
        (r.old_label?`  "${r.old_label}"→"${r.new_label}"`:(r.new_label?`  "${r.new_label}"`:''))+
        (r.reason?`  — ${r.reason}`:'')).map(esc).join('\n')+`</pre></details>`;
  }
  if(nr.length){
    h+=`<details class="s2details"><summary>Vague raw labels held back for review (${nr.length}; no generic "other" bucket)</summary><pre>`+
      nr.map(r=>`• ${r.raw_label}`+(r.reason?`  — ${r.reason}`:'')).map(esc).join('\n')+`</pre></details>`;
  }
  host.innerHTML=h;
}
function s2RenderParentThemes(pt, hostId, headId, bare){
  hostId=hostId||'s2-parent'; headId=headId||'s2sec-parent';
  const host=document.getElementById(hostId); const head=document.getElementById(headId);
  if(!host) return;
  if(!pt||!pt.themes||!pt.themes.length){ host.innerHTML=''; if(head) head.style.display='none'; return; }
  if(head) head.style.display='';
  const M=pt.meta||{};
  let h=`<div class="card">`;
  if(!bare){
    h+=`<div class="note" style="margin-bottom:8px">${esc(M.note||'')}</div>`;
    // splits applied (EVSUB_014 → 014a/014b)
    (pt.splits_applied||[]).forEach(s=>{
      h+=`<div class="note" style="margin:2px 0 8px"><b>Split applied:</b> <code>${esc(s.from)}</code> &rarr; `+
         `<code>${esc(s.a.id)}</code> ${esc(s.a.label)} (${s.a.n_paragraphs}p) + `+
         `<code>${esc(s.b.id)}</code> ${esc(s.b.label)} (${s.b.n_paragraphs}p). `+
         `<span style="color:var(--muted)">Rule: ${esc(M.split_014_rule||'')}</span></div>`;
    });
  }
  h+=`<div class="tablewrap" style="overflow:auto"><table class="s2tbl" style="min-width:1060px"><thead><tr>`+
     `<th style="width:30px">#</th><th style="min-width:160px">Parent theme</th>`+
     `<th style="min-width:460px">Child subtopics</th>`+
     `<th style="text-align:right">Paras</th><th style="text-align:right">L / R</th>`+
     `<th style="min-width:220px">Definition</th></tr></thead><tbody>`;
  pt.themes.forEach((t,i)=>{
    const subs=(t.children||[]).map(c=>{
      const der=c.derived_from?` title="split from ${esc(c.derived_from)}"`:'';
      return `<span${der}><b>${esc(c.subtopic_id)}</b> ${esc(c.label)} `+
             `<span style="color:var(--muted)">(${c.n_paragraphs}p)</span></span>`;
    }).join('<span style="color:var(--muted)"> &nbsp;&middot;&nbsp; </span>');
    const L=(t.lean&&t.lean.Left)||0, R=(t.lean&&t.lean.Right)||0;
    h+=`<tr style="border-top:1px solid #eee">`+
       `<td style="text-align:right;color:var(--muted);vertical-align:top">${i+1}</td>`+
       `<td class="s2tlabel" style="vertical-align:top"><b>${esc(t.label)}</b></td>`+
       `<td style="vertical-align:top;font-size:12.5px;line-height:1.7">${subs}</td>`+
       `<td style="text-align:right;font-weight:600;vertical-align:top">${t.n_paragraphs}</td>`+
       `<td style="text-align:right;white-space:nowrap;vertical-align:top">${L} / ${R}</td>`+
       `<td style="vertical-align:top;font-size:12.5px;color:var(--muted)">${esc(t.description||'')}</td></tr>`;
  });
  h+=`</tbody></table></div>`;
  if(!bare){
    // split candidates (e.g. EVSUB_022) flagged for inventory review
    const sc=pt.split_candidates||[];
    if(sc.length){
      h+=`<details class="s2details" style="margin-top:8px"><summary>Further split candidates flagged for inventory review (${sc.length})</summary><div style="padding:6px 14px 12px">`;
      sc.forEach(c=>{ h+=`<div class="s2why" style="margin:4px 0"><code>${esc(c.subtopic_id)}</code> — ${esc(c.reason)}</div>`; });
      h+=`</div></details>`;
    }
    h+=`<div class="note" style="margin-top:8px">"Paras" = distinct sampled paragraphs touching the theme; a paragraph can touch several themes, so column totals exceed the EV-paragraph count. This is a manual roll-up overlay — it does not change the discovered inventory above.</div>`;
  }
  h+=`</div>`;
  host.innerHTML=h;
}
window.s2Scroll=function(id, ev){
  if(ev) ev.preventDefault();
  // these anchors live on the Step 2 OVERVIEW page; switch to it first if needed
  if(VIEWS.step2sub && !VIEWS.step2sub.classList.contains('active')) showView('step2sub');
  const el=document.getElementById(id); if(!el) return;
  el.scrollIntoView({behavior:'smooth',block:'start'});
  document.querySelectorAll('#step2-subnav .navlink').forEach(a=>a.classList.remove('active'));
  const link=document.getElementById('s2nav-'+id); if(link) link.classList.add('active');
};
function s2BuildSubnav(){
  const bar=document.getElementById('step2-subnav'); if(!bar) return;
  if(window.__RESULTS_ONLY){
    // collaborator results page: no overview section links, just the two result pages
    bar.innerHTML='<span class="subbar-label">Step 2a pages:</span>'+
      '<a href="#step2sum" class="navlink navlink-page">Results summary &rarr;</a>'+
      '<a href="#step2val" class="navlink navlink-page">Paragraph validation &rarr;</a>';
    return;
  }
  const secs=[
    ['s2sec-method','Method &amp; prompts'],
    ['s2sec-examples','Worked example'],
    ['s2sec-cost','Cost'],
    ['s2sec-sat','Saturation'],
    ['s2sec-newbatch','New per batch'],
    ['s2sec-inv','Inventory'],
  ];
  if(D.step2_parent_themes && S2OVVER==='new') secs.push(['s2sec-parent','Parent themes']);
  if(D.step2_ab && S2OVVER==='old') secs.push(['s2sec-ab','Model A/B']);
  bar.innerHTML='<span class="subbar-label">Step 2a sections:</span>'+
    secs.map(([id,lab])=>`<a href="#step2sub" id="s2nav-${id}" class="navlink" onclick="s2Scroll('${id}',event)">${lab}</a>`).join('')+
    `<a href="#step2sum" class="navlink navlink-page">Results summary &rarr;</a>`+
    `<a href="#step2val" class="navlink navlink-page">Paragraph validation &rarr;</a>`;
}
function s2HaveData(){ const V=D.step2_subtopic; return !!(V&&V.paragraph_samples&&V.inventory); }
function s2Init(){ // idempotent shared-state init (both Step 2 pages use it)
  if(S2DATA) return;
  const V=D.step2_subtopic; S2DATA=V; S2SUBS=(V.inventory&&V.inventory.subtopics)||[]; S2LABELS=s2LoadStore();
  // parent themes + map of (base) subtopic id -> parent theme label(s), for the validation page
  S2THEMES=(D.step2_parent_themes&&D.step2_parent_themes.themes)||[];
  S2SUB2THEME={}; S2THEME_LABEL={};
  S2THEMES.forEach(t=>{ S2THEME_LABEL[t.theme_id]=t.label;
    (t.children||[]).forEach(c=>{ const base=(c.subtopic_id||'').replace(/^(EVSUB_\d+)[ab]$/,'$1');
      (S2SUB2THEME[base]=S2SUB2THEME[base]||[]);
      if(S2SUB2THEME[base].indexOf(t.label)<0) S2SUB2THEME[base].push(t.label); }); });
}
function s2ThemesFor(ids){ const out=[]; (ids||[]).forEach(id=>{ (S2SUB2THEME[id]||[]).forEach(lb=>{ if(out.indexOf(lb)<0) out.push(lb); }); }); return out; }
function s2ThemeOptions(sel){
  let o='<option value="">— select —</option>';
  S2THEMES.forEach(t=>{ o+=`<option value="${esc(t.theme_id)}"${t.theme_id===sel?' selected':''}>${esc(t.label)}</option>`; });
  return o;
}
/* ---- Step 2 OVERVIEW page (everything except the long paragraph browser) ---- */
function renderStep2Sub(){
  if(!s2HaveData()){
    const m=document.getElementById('s2-method');
    if(m) m.innerHTML='<div class="note">No Step 2 discovery set found. Build it with '+
      '<code>step2_subtopic_analysis/step2a_subtopic_discovery/step2a_run_all.py</code> then rebuild this dashboard.</div>';
    return;
  }
  s2Init(); s2BuildSubnav();
  s2RenderModelToggle();
  const OV=s2OvData()||S2DATA;
  s2RenderMethod(OV.meta||{});
  s2RenderExamples(OV.llm_examples||[]);
  s2RenderCost(OV.cost_summary||null);
  s2RenderSaturation(OV.batch_summary||[]);
  s2RenderNewByBatch(OV.new_subtopics_by_batch||[]);
  s2RenderInventory(OV.inventory||{});
  s2RenderAudit(OV);
  // Step 2a-4 parent themes is a new-run overlay; show only on the new toggle.
  s2RenderParentThemes(S2OVVER==='new' ? (D.step2_parent_themes||null) : null);
  // A/B (gpt-5-nano vs gpt-5.4-nano extraction) belongs with the old run; hide on the new run.
  s2RenderAB(S2OVVER==='old' ? (D.step2_ab||null) : null);
  const vc=document.getElementById('s2-valcount');
  if(vc) vc.textContent=`${S2DATA.paragraph_samples.length} sampled paragraphs are ready for review.`;
}
/* ---- Step 2 PARAGRAPH-VALIDATION page (its own view) ---- */
function s2ValDraw(){
  const V=S2DATA, list=document.getElementById('s2-list');
  const leanSel=document.getElementById('s2-lean'), subSel=document.getElementById('s2-sub');
  const lf=leanSel.value, sf=subSel.value;
  const rows=V.paragraph_samples.filter(s=>{
    if(lf && s.lean!==lf) return false;
    if(sf && !(s.assigned_subtopic_ids||[]).includes(sf)) return false;
    return true;
  });
  document.getElementById('s2-count').textContent=`${rows.length} of ${V.paragraph_samples.length} paragraphs`;
  list.innerHTML = rows.map(s=>{
    const pid=s2Pid(s), st=S2LABELS[pid]||{};
    const chips=(s.assigned_subtopic_labels||[]).map(l=>`<span class="s2tag">${esc(l)}</span>`).join('') || '<span class="note">none</span>';
    const themes=s2ThemesFor(s.assigned_subtopic_ids);
    const themeChips=themes.length?themes.map(l=>`<span class="s2tag">${esc(l)}</span>`).join('') : '<span class="note">—</span>';
    const subhd='font-weight:700;font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em;margin:8px 0 2px';
    return `<div class="s2card"><div class="s2cols">
      <div>
        <div class="v1meta"><span class="v1lean ${esc(s.lean)}">${esc(s.lean)}</span>
          &nbsp;${esc(s.newspaper||'')} · ${esc(s.year||'')} · <code>${esc(pid)}</code></div>
        ${s.headline?`<div class="s2why" style="margin:4px 0 6px">Article: ${esc(s.headline)}</div>`:''}
        <div class="s2ptext">${s2Highlight(s.paragraph_text, s.evidence_spans)}</div>
      </div>
      <div>
        <div class="s2assign"><b style="font-size:12px">model assigned subtopic(s):</b><div class="s2tags">${chips}</div>
          ${s.raw_subtopics?`<div class="s2why">raw labels: ${esc(s.raw_subtopics)}</div>`:''}
          <div style="${subhd};margin-top:6px">parent theme(s)</div><div class="s2tags">${themeChips}</div></div>
        <div class="s2form">
          <div class="mh" style="display:flex;justify-content:space-between;font-weight:700;font-size:12.5px;margin-bottom:2px">
            <span>Your judgement</span><span class="s2saved" id="s2-saved-${pid}"></span></div>
          <div style="${subhd}">Subtopics</div>
          <div class="frow">
            <label>Subtopic (primary)<select onchange="s2Set('${pid}','human_subtopic_1',this.value)">${s2SubOptions(st.human_subtopic_1)}</select></label>
            <label>2nd subtopic (optional)<select onchange="s2Set('${pid}','human_subtopic_2',this.value)">${s2SubOptions(st.human_subtopic_2)}</select></label>
            <label>3rd subtopic (optional)<select onchange="s2Set('${pid}','human_subtopic_3',this.value)">${s2SubOptions(st.human_subtopic_3)}</select></label>
          </div>
          <div style="${subhd}">Parent themes</div>
          <div class="frow">
            <label>Domain theme<select onchange="s2Set('${pid}','human_theme_1',this.value)">${s2ThemeOptions(st.human_theme_1)}</select></label>
            <label>2nd theme (optional)<select onchange="s2Set('${pid}','human_theme_2',this.value)">${s2ThemeOptions(st.human_theme_2)}</select></label>
            <label>3rd theme (optional)<select onchange="s2Set('${pid}','human_theme_3',this.value)">${s2ThemeOptions(st.human_theme_3)}</select></label>
          </div>
          <div class="frow"><label style="flex:1">Notes
            <input type="text" value="${esc(st.human_notes||'')}" placeholder="optional"
              oninput="s2Set('${pid}','human_notes',this.value)"></label></div>
        </div>
      </div>
    </div></div>`;
  }).join('') || '<div class="note">No paragraphs match the current filters.</div>';
}
function renderStep2Val(){
  const list=document.getElementById('s2-list');
  if(!s2HaveData()){ if(list) list.innerHTML='<div class="note">No Step 2 discovery set found.</div>'; return; }
  s2Init(); s2BuildSubnav();
  const subSel=document.getElementById('s2-sub');
  if(!__s2Wired){
    subSel.innerHTML='<option value="">All</option>'+S2SUBS.map(e=>`<option value="${esc(e.subtopic_id)}">${esc(e.subtopic_id+' · '+e.label)}</option>`).join('');
    document.getElementById('s2-lean').addEventListener('change',s2ValDraw);
    subSel.addEventListener('change',s2ValDraw);
    document.getElementById('s2-dl-csv').addEventListener('click',s2DownloadCSV);
    document.getElementById('s2-clear').addEventListener('click',()=>{
      if(!confirm('Clear ALL your Step 2 judgements? This cannot be undone.')) return;
      S2LABELS={}; s2Persist(); s2ValDraw(); s2Progress(); });
    __s2Wired=true;
  }
  s2ValDraw(); s2Progress();
}
/* ---- Step 2 RESULTS SUMMARY page (copies of the parent-theme + inventory tables) ---- */
function renderStep2Sum(){
  if(!s2HaveData()){
    const m=document.getElementById('s2sum-inv');
    if(m) m.innerHTML='<div class="note">No Step 2 discovery set found.</div>';
    return;
  }
  s2Init(); s2BuildSubnav();
  s2RenderParentThemes(D.step2_parent_themes||null,'s2sum-parent','s2sum-sec-parent',true);
  s2RenderInventory((D.step2_subtopic&&D.step2_subtopic.inventory)||{}, 's2sum-inv','sum-',true);
}

/* ---------- view routing (tabbed sub-pages) ---------- */
const VIEWS={dashboard:document.getElementById('view-dashboard'),
             articles:document.getElementById('view-articles'),
             lookup:document.getElementById('view-lookup'),
             step1val:document.getElementById('view-step1val'),
             step2sub:document.getElementById('view-step2sub'),
             step2val:document.getElementById('view-step2val'),
             step2sum:document.getElementById('view-step2sum')};
// 'Step 0 · data cleaning' covers both the dashboard view and the articles browser.
const TABS={dashboard:'tab-step0',articles:'tab-step0',step1val:'tab-step1',
            step2sub:'tab-step2',step2val:'tab-step2',step2sum:'tab-step2',lookup:'tab-lookup'};
function showView(v){
  Object.keys(VIEWS).forEach(k=>{ if(VIEWS[k]) VIEWS[k].classList.toggle('active',k===v); });
  document.querySelectorAll('nav.bar .navtab').forEach(a=>a.classList.remove('active'));
  const activeTab=document.getElementById(TABS[v]); if(activeTab) activeTab.classList.add('active');
  // the Step 0 section sub-nav is only shown for the Step-0 views (dashboard + articles browser)
  const sub=document.getElementById('step0-subnav');
  if(sub) sub.classList.toggle('show', v==='dashboard'||v==='articles');
  const sub2=document.getElementById('step2-subnav');
  if(sub2) sub2.classList.toggle('show', v==='step2sub'||v==='step2val'||v==='step2sum');
  if(v==='articles') renderArticles();
  if(v==='lookup') renderLookup();
  if(v==='step1val') renderStep1Val();
  if(v==='step2sub') renderStep2Sub();
  if(v==='step2val') renderStep2Val();
  if(v==='step2sum') renderStep2Sum();
  window.scrollTo(0,0);
}
function v1SubActive(h){
  document.querySelectorAll('nav.subbar .navlink').forEach(a=>a.classList.remove('active'));
  const link=document.querySelector(`nav.subbar .navlink[href="${h}"]`); if(link) link.classList.add('active');
}
function route(){
  const h=location.hash;
  if(window.__RESULTS_ONLY){
    // collaborator results page: Step 1, Step 2a results/validation, and Article lookup are
    // reachable; default landing is the Step 2a results summary
    if(['#step1val','#step2sum','#step2val','#lookup'].indexOf(h)<0 && h.indexOf('#lookup=')!==0){
      showView('step2sum'); return; }
  }
  if(h==='#articles'){ showView('articles'); v1SubActive('#articles'); }
  else if(h==='#step1val'){ showView('step1val'); }
  else if(h==='#step2sub'){ showView('step2sub'); }
  else if(h==='#step2val'){ showView('step2val'); }
  else if(h==='#step2sum'){ showView('step2sum'); }
  else if(h==='#lookup' || h.indexOf('#lookup=')===0){
    showView('lookup');
    if(h.indexOf('#lookup=')===0 && window.__lookupShow){ window.__lookupShow(decodeURIComponent(h.slice(8))); }
  }
  else {
    showView('dashboard');
    v1SubActive(h||'#overview');
    if(h){ const t=document.querySelector(h); if(t){ t.scrollIntoView({behavior:'smooth',block:'start'}); } }
  }
}
window.addEventListener('hashchange',route);
route();

/* ---------- methods ---------- */
document.getElementById('methods-body').innerHTML = `
<h3 style="margin-top:0">Stage 1 &middot; Parse</h3>
<p>120 LexisNexis DOCX files are parsed; articles are split on "End of Document" markers. No article is
dropped &mdash; short (<code>too_short</code>, &lt;50 words) or body-less articles are only flagged.</p>
<h3>Stage 2 &middot; Deduplication (within newspaper)</h3>
<p><strong>Level 1 (exact):</strong> identical normalised body hash. <strong>Level 2 (near):</strong>
MinHash/LSH candidates confirmed at Jaccard&nbsp;&ge;&nbsp;0.85. <strong>Keep rule</strong> per duplicate
group: longest body &rarr; "National Edition" &rarr; earliest date &rarr; first <code>article_id</code>
alphabetically. Cross-outlet duplicates are clustered and flagged (<code>content_id</code>), never dropped.</p>
<h3>Stage 3 &middot; EV relevance filter</h3>
<p>An inclusive keyword screen using strong EV phrases/abbreviations and context/policy keywords.
An article is retained if any pass-rule matches (strong term in headline / highlight / first 3 paragraphs;
&ge;2 strong in body; 1 strong + 1 context; or &ge;2 context terms). Articles matching none are excluded.</p>
<h3>Stage 4-5 &middot; Sentences</h3>
<p>Retained articles are tokenised with NLTK; sentences with fewer than 5 words are dropped.</p>
<p class="note">All counts on this page are computed directly from the machine-readable Step&nbsp;0 outputs;
<code>step0_report.txt</code> is used only for the reconciliation check above.</p>`;

document.getElementById('footer').innerHTML =
  `Generated ${D.generated_at} · source: 00_Data/cleaned_dataset · fully offline (vendored Plotly + simple-datatables)`;
"""


if __name__ == "__main__":
    main()
