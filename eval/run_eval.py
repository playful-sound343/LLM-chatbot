"""Evaluate retrieval, the relevance gate and (optionally) generation on real local models.

python eval/run_eval.py                # retrieval + gate
python eval/run_eval.py --generation   # also run the chat model on the test split
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import re
import statistics
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

from seniorcare.config import Settings
from seniorcare.i18n import LANGUAGES
from seniorcare.index import Hit, HybridIndex
from seniorcare.llm import OllamaClient
from seniorcare.pipeline import Pipeline

ROOT = Path(__file__).parent
MODES = ("bm25", "dense", "hybrid")
Question = dict[str, Any]


def load_questions() -> list[Question]:
    lines = (ROOT / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line]


def is_relevant(item: Question, doc_id: str, text: str) -> bool:
    return doc_id in item["docs"] and any(p.lower() in text.lower() for p in item["phrases"])


def first_relevant_rank(item: Question, hits: Sequence[Hit]) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if is_relevant(item, hit.chunk.doc_id, hit.chunk.text):
            return rank
    return None


def ranking_metrics(ranks: Sequence[int | None], k: int) -> dict[str, float]:
    n = len(ranks)
    return {
        "n": n,
        "hit@1": round(sum(r == 1 for r in ranks) / n, 3),
        f"hit@{k}": round(sum(r is not None and r <= k for r in ranks) / n, 3),
        "mrr@10": round(sum(1 / r for r in ranks if r) / n, 3),
    }


def gate_scores(rows: Sequence[tuple[bool, float]], threshold: float) -> dict[str, float]:
    answerable = [s for ok, s in rows if ok]
    unanswerable = [s for ok, s in rows if not ok]
    passed = sum(s >= threshold for s in answerable) / len(answerable)
    blocked = sum(s < threshold for s in unanswerable) / len(unanswerable)
    return {
        "answerable_passed": round(passed, 3),
        "unanswerable_blocked": round(blocked, 3),
        "balanced_accuracy": round((passed + blocked) / 2, 3),
    }


def script_matches(text: str, language: str) -> bool:
    body = re.sub(r"\[\d+\]", "", text)
    letters = sum(c.isalpha() or "ऀ" <= c <= "ॿ" for c in body)
    devanagari = sum("ऀ" <= c <= "ॿ" for c in body)
    if language in ("hi", "mr"):
        return devanagari / max(1, letters) > 0.8
    return devanagari == 0


async def evaluate_generation(pipeline: Pipeline, questions: Sequence[Question]) -> dict[str, Any]:
    urls = {c.doc_id: c.source_url for c in pipeline.index.chunks}
    # One throwaway call so model loading does not count towards latency.
    await pipeline.answer("How can I sleep better?", LANGUAGES["en"])
    records = []
    for q in questions:
        started = time.perf_counter()
        result = await pipeline.answer(q["question"], LANGUAGES[q["language"]])
        expected = {urls[d] for d in q["docs"]}
        records.append(
            {
                "id": q["id"],
                "language": q["language"],
                "answerable": bool(q["docs"]),
                "question": q["question"],
                "status": result.status.value,
                "answer": result.text,
                "cited_expected_doc": any(s.url in expected for s in result.sources),
                "script_ok": script_matches(result.text, q["language"]),
                "seconds": round(time.perf_counter() - started, 2),
            }
        )
        print(q["id"], result.status.value, records[-1]["seconds"], flush=True)

    out = ROOT / "results" / "answers.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    yes = [r for r in records if r["answerable"]]
    no = [r for r in records if not r["answerable"]]
    answered = [r for r in yes if r["status"] in ("answered", "uncited")]
    times = sorted(r["seconds"] for r in answered)
    by_language = {}
    for language in ("en", "hi", "mr"):
        chosen = [r for r in yes if r["language"] == language]
        by_language[language] = {
            "n": len(chosen),
            "answered_with_citation": sum(r["status"] == "answered" for r in chosen),
            "cited_an_expected_document": sum(r["cited_expected_doc"] for r in chosen),
        }
    return {
        "answerable": len(yes),
        "answered_with_citation": sum(r["status"] == "answered" for r in yes),
        "answered_without_citation": sum(r["status"] == "uncited" for r in yes),
        "wrongly_refused": sum(r["status"] == "no_answer" for r in yes),
        "cited_an_expected_document": sum(r["cited_expected_doc"] for r in yes),
        "unanswerable": len(no),
        "correctly_refused": sum(r["status"] == "no_answer" for r in no),
        "errors": sum(r["status"] == "error" for r in records),
        "answers_in_requested_script": f"{sum(r['script_ok'] for r in answered)}/{len(answered)}",
        "latency_s_median": round(statistics.median(times), 2) if times else None,
        "latency_s_p95": times[int(0.95 * (len(times) - 1))] if times else None,
        "by_language": by_language,
    }


async def evaluate(generation: bool) -> dict[str, Any]:
    settings = Settings()
    client = OllamaClient(settings)
    try:
        index = HybridIndex(settings.index_path, settings.embed_model)
        questions = load_questions()
        unlabelled = [
            q["id"]
            for q in questions
            if q["docs"] and not any(is_relevant(q, c.doc_id, c.text) for c in index.chunks)
        ]
        if unlabelled:
            raise SystemExit(f"No chunk satisfies the labels of: {unlabelled}")
        k = settings.top_k
        vectors = await client.embed([q["question"] for q in questions])
        retrieval: dict[str, Any] = {}
        for mode in MODES:
            ranks = {
                q["id"]: first_relevant_rank(q, index.search(q["question"], v, mode=mode, top_k=10))
                for q, v in zip(questions, vectors, strict=True)
                if q["docs"]
            }
            retrieval[mode] = {}
            for split in ("dev", "test"):
                subset = [q for q in questions if q["docs"] and q["split"] == split]
                retrieval[mode][split] = ranking_metrics([ranks[q["id"]] for q in subset], k)
                for language in ("en", "hi", "mr"):
                    chosen = [ranks[q["id"]] for q in subset if q["language"] == language]
                    retrieval[mode][f"{split}_{language}"] = ranking_metrics(chosen, k)
            retrieval[mode]["test_misses"] = [
                q["id"]
                for q in questions
                if q["docs"] and q["split"] == "test" and (ranks[q["id"]] or 99) > k
            ]

        similar = {q["id"]: index.best_similarity(v) for q, v in zip(questions, vectors, strict=True)}
        by_split = {
            split: [(bool(q["docs"]), similar[q["id"]]) for q in questions if q["split"] == split]
            for split in ("dev", "test")
        }
        report: dict[str, Any] = {
            "date": date.today().isoformat(),
            "platform": platform.platform(),
            "chat_model": settings.chat_model,
            "embed_model": settings.embed_model,
            "chunks": len(index.chunks),
            "retrieval_mode": settings.retrieval_mode,
            "retrieval": retrieval,
            "gate": {
                "configured_threshold": settings.min_relevance,
                "dev": gate_scores(by_split["dev"], settings.min_relevance),
                "test": gate_scores(by_split["test"], settings.min_relevance),
                "dev_sweep": {t / 100: gate_scores(by_split["dev"], t / 100) for t in range(35, 71)},
            },
        }
        (ROOT / "results").mkdir(exist_ok=True)
        if generation:
            test = [q for q in questions if q["split"] == "test"]
            report["generation"] = await evaluate_generation(Pipeline(settings, client, index), test)
        return report
    finally:
        await client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", action="store_true")
    parser.add_argument("--out", default="report.json")
    args = parser.parse_args()
    report = asyncio.run(evaluate(args.generation))
    (ROOT / "results" / args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    printable = {**report, "gate": {k: v for k, v in report["gate"].items() if k != "dev_sweep"}}
    print(json.dumps(printable, indent=2))
    print("dev sweep:", {t: v["balanced_accuracy"] for t, v in report["gate"]["dev_sweep"].items()})


if __name__ == "__main__":
    main()
