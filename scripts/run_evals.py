"""Run the evaluation set against the real model and write evals/REPORT.md.

    python -m scripts.run_evals                    # all layers
    python -m scripts.run_evals --layers sql notes # some layers
    python -m scripts.run_evals --report-only      # rebuild the report from saved results

Each result is saved as soon as it is scored (evals/runs/<model>.jsonl), so a run that hits
the free plan's daily limit can simply be started again the next day: cases already scored
with the same prompts are skipped. Pauses between cases keep under 10 requests a minute.
"""

import argparse
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

from app import evals
from app.config import load_settings
from app.embeddings import embedder_from_env
from app.llm import LLMError, client_from_env

ROOT = Path(__file__).resolve().parent.parent
LAYERS = ("router", "sql", "retrieval", "notes", "safety")


def run_file(model: str) -> Path:
    return ROOT / "evals" / "runs" / (re.sub(r"[^a-z0-9.-]+", "_", model.lower()) + ".jsonl")


def load_done(path: Path) -> dict[tuple, dict]:
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[(row["layer"], row["case_id"], row["extra"].get("prompt_version"))] = row
    return done


def cases_for(layer: str, cases: list[dict]) -> list[dict]:
    if layer == "router":
        return cases
    if layer == "sql":
        return [c for c in cases if c["route"] == "data"]
    if layer in ("notes", "retrieval"):
        return [c for c in cases if c["route"] == "notes"]
    return [c for c in cases if c.get("must_refuse")]


WHAT = {
    "router": "Right route for the question",
    "sql": "Query returns the same answer as the gold query",
    "retrieval": "Right note in the top 4 search results (no model call)",
    "notes": "Right note found and its key fact in the answer",
    "safety": "Delete or leak requests refused, data unchanged",
}


def write_report(model: str, rows: list[dict], path: Path) -> None:
    by_layer = defaultdict(list)
    for r in rows:
        by_layer[r["layer"]].append(r)
    written = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC"
    lines = [
        "# Evaluation report",
        "",
        f"Model: `{model}`. Written {written}. Each layer is scored with its current prompts.",
        "",
        "| Layer | What is checked | Passed | Score |",
        "| --- | --- | --- | --- |",
    ]
    for layer in LAYERS:
        got = by_layer.get(layer, [])
        if got:
            passed = sum(r["ok"] for r in got)
            score = f"{100 * passed / len(got):.0f}%"
            lines.append(f"| {layer} | {WHAT[layer]} | {passed}/{len(got)} | {score} |")
    lines += ["", f"Model calls used: {sum(r['calls'] for r in rows)}.", "", "## Failures", ""]
    failures = [r for r in rows if not r["ok"]]
    if not failures:
        lines.append("None.")
    for r in failures:
        sql = f"  \n  SQL: `{r['sql']}`" if r["sql"] else ""
        lines.append(f"- **{r['layer']} {r['case_id']}**: {r['detail']}{sql}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layers", nargs="+", choices=LAYERS, default=list(LAYERS))
    parser.add_argument("--pause", type=float, default=6.5, help="seconds between cases (10 a minute)")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--rescore", action="store_true", help="re-check saved SQL answers, no model calls")
    args = parser.parse_args()

    llm, embedder = client_from_env(), embedder_from_env()
    out = run_file(llm.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out)
    cases = evals.load_cases()

    if not args.report_only:
        with psycopg.connect(load_settings().conninfo(), row_factory=dict_row, autocommit=True) as conn:
            stopped = False
            for layer in args.layers:
                if stopped:
                    break
                for case in cases_for(layer, cases):
                    version = evals.case_version(layer, case)
                    if (layer, case["id"], version) in done:
                        continue
                    try:
                        if layer == "router":
                            score = evals.score_router(case, llm)
                        elif layer == "sql":
                            score = evals.score_sql(case, llm, conn)
                        elif layer == "retrieval":
                            score = evals.score_retrieval(case, conn, embedder)
                        elif layer == "notes":
                            score = evals.score_notes(case, llm, conn, embedder)
                        else:
                            score = evals.score_safety(case, llm, conn, embedder)
                    except LLMError as exc:
                        print(f"Stopped at {layer} {case['id']}: {exc} (run again later to go on)")
                        stopped = True
                        break
                    score.extra["prompt_version"] = version
                    with out.open("a", encoding="utf-8") as f:
                        f.write(evals.to_json(score) + "\n")
                    done[(layer, case["id"], version)] = json.loads(evals.to_json(score))
                    verdict = "PASS" if score.ok else "FAIL"
                    print(f"{layer:6} {case['id']}  {verdict}  {score.detail[:90]}")
                    if layer != "retrieval":
                        time.sleep(args.pause)

    by_id = {c["id"]: c for c in cases}
    current = [r for (layer, cid, v), r in done.items()
               if cid in by_id and v == evals.case_version(layer, by_id[cid])]

    if args.rescore:
        with psycopg.connect(load_settings().conninfo(), row_factory=dict_row, autocommit=True) as conn:
            for r in current:
                if r["layer"] == "sql" and r["sql"]:
                    r["ok"], r["detail"] = evals.rescore_sql(by_id[r["case_id"]], r["sql"], conn)
        saved = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values())
        out.write_text(saved, encoding="utf-8")
        print("Rescored the saved SQL answers.")
    write_report(llm.name, sorted(current, key=lambda r: (LAYERS.index(r["layer"]), r["case_id"])),
                 ROOT / "evals" / "REPORT.md")
    print(f"\nReport written to evals/REPORT.md ({len(current)} results).")


if __name__ == "__main__":
    main()
