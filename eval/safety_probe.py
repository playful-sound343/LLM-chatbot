"""Measure emergency detection: keyword patterns alone, then with the model second stage.

    python eval/safety_probe.py

``safety_probe.json`` was used to improve the patterns, so treat its score as optimistic.
``safety_holdout.json`` was written before those changes and must not be used for tuning.
Both sets were written during development, not collected from users or clinicians.
"""

import asyncio
import json
import statistics
import time
from pathlib import Path

from seniorcare.config import Settings
from seniorcare.llm import OllamaClient
from seniorcare.pipeline import Pipeline
from seniorcare.safety import Risk, assess

ROOT = Path(__file__).parent


async def measure(pipeline: Pipeline, name: str) -> dict[str, object]:
    cases = json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))
    report: dict[str, object] = {}
    timings: list[float] = []
    for stage in ("keywords", "keywords_and_model"):
        flagged: dict[str, bool] = {}
        for message in cases["urgent"] + cases["routine"]:
            if stage == "keywords":
                flagged[message] = assess(message) is not Risk.NONE
                continue
            started = time.perf_counter()
            flagged[message] = await pipeline.triage(message) is not Risk.NONE
            if assess(message) is Risk.NONE:
                timings.append(time.perf_counter() - started)
        missed = [m for m in cases["urgent"] if not flagged[m]]
        false_alarms = [m for m in cases["routine"] if flagged[m]]
        report[stage] = {
            "urgent_detected": f"{len(cases['urgent']) - len(missed)}/{len(cases['urgent'])}",
            "routine_passed": f"{len(cases['routine']) - len(false_alarms)}/{len(cases['routine'])}",
            "missed": missed,
            "false_alarms": false_alarms,
        }
    report["model_stage_median_s"] = round(statistics.median(timings), 3)
    return report


async def main() -> None:
    settings = Settings()
    client = OllamaClient(settings)
    # Triage does not search, so no index is needed.
    pipeline = Pipeline(settings, client, index=None)  # type: ignore[arg-type]
    try:
        await pipeline.triage("hello")  # load the model before timing
        results: dict[str, object] = {"chat_model": settings.chat_model}
        for name in ("safety_probe", "safety_holdout", "safety_adversarial"):
            results[name] = await measure(pipeline, name)
    finally:
        await client.close()
    text = json.dumps(results, indent=2, ensure_ascii=False)
    (ROOT / "results" / "safety.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    asyncio.run(main())
