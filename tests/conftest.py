"""Fixtures: a deterministic fake model so tests need no Ollama, network or GPU."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import pytest

from seniorcare.config import Settings
from seniorcare.index import HybridIndex, build_index
from seniorcare.llm import Message, ModelError

VOCABULARY = ("fall", "sleep", "medicine", "stroke", "walk", "night", "नींद")


class FakeModel:
    """Embeds by counting vocabulary words and replays scripted chat replies."""

    def __init__(self) -> None:
        self.reply = "Keep your floors clear [1]."
        self.triage = "NONE"
        self.rewrite: str | None = None
        self.fail = False
        self.calls: list[list[Message]] = []
        self.triage_seen: list[list[Message]] = []

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if self.fail:
            raise ModelError("backend down")
        return [
            [float(len(re.findall(word, text.lower()))) for word in VOCABULARY] + [0.01] for text in texts
        ]

    async def chat(
        self, messages: list[Message], *, max_tokens: int | None = None, temperature: float | None = None
    ) -> AsyncIterator[str]:
        if self.fail:
            raise ModelError("backend down")
        system = messages[0]["content"]
        if system.startswith("You screen messages"):
            self.triage_seen.append(messages)
            yield self.triage
            return
        self.calls.append(messages)
        reply = self.rewrite or "" if system.startswith("Rewrite") else self.reply
        for start in range(0, len(reply), 4):
            yield reply[start : start + 4]

    async def available_models(self) -> list[str]:
        if self.fail:
            raise ModelError("backend down")
        return ["gemma3:4b", "bge-m3:latest"]

    async def close(self) -> None:
        pass


def write_doc(folder: Path, name: str, title: str, body: str) -> Path:
    path = folder / f"{name}.md"
    front = f"---\ntitle: {title}\nsource_url: https://example.org/{name}\n---\n\n"
    path.write_text(front + body, encoding="utf-8")
    return path


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    write_doc(
        corpus, "falls", "Falls", "## Prevention\n\nTo avoid a fall, keep floors clear and walk with care."
    )
    write_doc(corpus, "sleep", "Sleep", "## Habits\n\nSleep at the same time every night.")
    write_doc(corpus, "meds", "Medicines", "## Safety\n\nKeep a list of every medicine you take.")
    write_doc(corpus, "hindi", "नींद", "## आदत\n\nरात को नींद के लिए एक ही समय पर सोएँ।")
    return Settings(
        _env_file=None,
        corpus_dir=corpus,
        index_path=tmp_path / "index.db",
        min_relevance=0.5,
        top_k=2,
        rate_limit_per_minute=1000,
    )


@pytest.fixture
def model() -> FakeModel:
    return FakeModel()


@pytest.fixture
async def index(settings: Settings, model: FakeModel) -> HybridIndex:
    await build_index(settings, model)
    return HybridIndex(settings.index_path, settings.embed_model)
