"""Evaluate Gemini text-to-symptom extraction and disease ranking.

From the repository root (with backend dependencies and .env configured):
    python backend/scripts/evaluate_text.py
    python backend/scripts/evaluate_text.py --limit 20 --output eval-results.csv
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import DATA_DIR, get_settings  # noqa: E402
from app.db import SessionLocal, engine  # noqa: E402
from app.llm.loop import Event, build_client, run_turn  # noqa: E402
from app.engine.matching import embed  # noqa: E402


def key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N rows")
    parser.add_argument("--top-k", type=int, default=5, help="Count a hit in top K")
    parser.add_argument("--cosine-threshold", type=float, default=0.80,
                        help="Semantic hit threshold for top-k label/prediction cosine (default: 0.80)")
    parser.add_argument("--output", type=Path, help="Save per-example predictions as CSV")
    args = parser.parse_args()
    source = DATA_DIR / "raw" / "eval" / "Symptom2Disease.csv"
    if not source.exists():
        parser.error(f"evaluation CSV not found: {source}")
    with source.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[:args.limit]
    if not get_settings().gemini_api_key:
        parser.error("GEMINI_API_KEY must be configured in backend/.env")

    client = build_client()
    outcomes: list[dict[str, str]] = []
    errors = 0
    try:
        async with SessionLocal() as session:
            for i, row in enumerate(rows, 1):
                history: list = []
                symptoms: list[str] = []
                candidates: list[dict] = []
                error = ""
                async for event in run_turn(session, client, history, row["text"], symptoms):
                    if event.kind == "error":
                        error = str(event.payload)
                    if event.kind == "tool_result" and event.payload.name == "diagnose":
                        candidates = (event.payload.result or {}).get("candidates", [])
                label = row["label"].strip()
                names = [c["name"] for c in candidates]
                label_vector = embed(label)
                similarities = [cosine(label_vector, embed(name)) for name in names]
                best_similarity = max(similarities[:args.top_k], default=0.0)
                hit = any(key(label) == key(name) for name in names[:args.top_k])
                errors += bool(error)
                outcomes.append({
                    "label": label,
                    "top1": names[0] if names else "",
                    "top_k": " | ".join(names[:args.top_k]),
                    "matched_symptoms": " | ".join(symptoms),
                    "correct_top1": str(bool(names) and key(label) == key(names[0])),
                    "correct_top_k": str(hit),
                    "top1_cosine": f"{similarities[0]:.4f}" if similarities else "",
                    "best_top_k_cosine": f"{best_similarity:.4f}" if names else "",
                    "cosine_hit": str(best_similarity >= args.cosine_threshold),
                    "error": error,
                    "text": row["text"],
                })
                print(f"[{i}/{len(rows)}] {label} -> {names[0] if names else 'NO CANDIDATE'}" + (f" ({error})" if error else ""), flush=True)
    finally:
        await engine.dispose()

    valid = [o for o in outcomes if not o["error"]]
    top1 = sum(o["correct_top1"] == "True" for o in valid)
    topk = sum(o["correct_top_k"] == "True" for o in valid)
    cosine_hits = sum(o["cosine_hit"] == "True" for o in valid)
    print(f"\nRows: {len(outcomes)}; successful: {len(valid)}; errors: {errors}")
    print(f"Top-1 accuracy: {top1}/{len(valid)} ({top1 / len(valid):.1%})" if valid else "Top-1 accuracy: n/a")
    print(f"Top-{args.top_k} accuracy: {topk}/{len(valid)} ({topk / len(valid):.1%})" if valid else f"Top-{args.top_k} accuracy: n/a")
    print(f"Top-{args.top_k} cosine hits (≥{args.cosine_threshold:.2f}): {cosine_hits}/{len(valid)} ({cosine_hits / len(valid):.1%})" if valid else "Cosine hits: n/a")
    if args.output:
        with args.output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(outcomes[0]) if outcomes else [])
            if outcomes:
                writer.writeheader()
                writer.writerows(outcomes)
        print(f"Per-row results: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
