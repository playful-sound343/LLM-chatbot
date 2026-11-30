"""The request path: safety check, query rewrite, retrieval, relevance gate, generation, citation check."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import asdict, dataclass, field
from enum import StrEnum

from . import metrics
from .config import Settings
from .i18n import Language
from .index import Hit, HybridIndex
from .llm import Message, ModelClient, ModelError
from .prompts import NO_ANSWER_TOKEN, answer_messages, rewrite_messages, triage_messages
from .safety import Risk, assess, is_general_question

log = logging.getLogger(__name__)
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class Status(StrEnum):
    ANSWERED = "answered"
    UNCITED = "uncited"  # answered, but with no valid citation: show with a warning
    NO_ANSWER = "no_answer"
    EMERGENCY = "emergency"
    CRISIS = "crisis"
    ERROR = "error"


@dataclass(frozen=True)
class Source:
    id: int
    title: str
    section: str
    url: str


@dataclass
class Result:
    text: str
    status: Status
    sources: list[Source] = field(default_factory=list)
    retrieval_query: str = ""
    top_similarity: float | None = None
    latency_ms: int = 0

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), "status": self.status.value}


@dataclass(frozen=True)
class Token:
    text: str


def check_citations(answer: str, hits: Sequence[Hit]) -> tuple[str, list[Source]]:
    """Drop citation numbers that point at no source and list the ones actually used."""
    used: dict[int, Source] = {}

    def replace(match: re.Match[str]) -> str:
        valid = [n for n in (int(x) for x in match.group(1).split(",")) if 1 <= n <= len(hits)]
        for n in valid:
            chunk = hits[n - 1].chunk
            used[n] = Source(n, chunk.title, chunk.section, chunk.source_url)
        return "".join(f"[{n}]" for n in valid)

    cleaned = CITATION.sub(replace, answer)
    cleaned = re.sub(r"[ \t]+([.,।])", r"\1", cleaned).strip()
    return cleaned, [used[n] for n in sorted(used)]


class Pipeline:
    def __init__(self, settings: Settings, client: ModelClient, index: HybridIndex) -> None:
        self.settings = settings
        self.client = client
        self.index = index

    async def _complete(self, messages: list[Message], max_tokens: int) -> str:
        """A short deterministic completion for internal steps."""
        stream = self.client.chat(messages, max_tokens=max_tokens, temperature=0.0)
        return "".join([token async for token in stream])

    async def triage(self, message: str) -> Risk:
        """Keyword patterns first, then the model for anything they did not match."""
        risk = assess(message)
        if risk is not Risk.NONE or not self.settings.model_triage or is_general_question(message):
            return risk
        try:
            verdict = (await self._complete(triage_messages(message), 6)).strip().upper()
        except ModelError:
            log.warning("model triage failed; relying on keyword patterns")
            return Risk.NONE
        for candidate in (Risk.CRISIS, Risk.EMERGENCY):
            if verdict.startswith(candidate.name):
                return candidate
        return Risk.NONE

    async def _retrieval_query(self, question: str, history: Sequence[Message]) -> str:
        if not history or not self.settings.rewrite_followups:
            return question
        try:
            rewritten = (await self._complete(rewrite_messages(question, history), 120)).strip()
        except ModelError:
            log.warning("query rewrite failed; using the original message")
            return question
        return rewritten if 0 < len(rewritten) <= self.settings.max_message_chars else question

    async def retrieve(self, query: str) -> tuple[list[Hit], float]:
        vector = (await self.client.embed([query]))[0]
        hits = self.index.search(
            query,
            vector,
            mode=self.settings.retrieval_mode,
            top_k=self.settings.top_k,
            candidate_k=self.settings.candidate_k,
        )
        return hits, self.index.best_similarity(vector)

    async def stream(
        self, question: str, language: Language, history: Sequence[Message] = ()
    ) -> AsyncIterator[Token | Result]:
        """Yield answer tokens as they arrive, then exactly one final ``Result``.

        The final ``Result.text`` is authoritative: clients replace streamed text with it,
        because citation checking and refusals are decided after generation.
        """
        started = time.perf_counter()

        def finish(result: Result) -> Result:
            result.latency_ms = int((time.perf_counter() - started) * 1000)
            metrics.REQUESTS.labels(status=result.status.value, language=language.code).inc()
            metrics.LATENCY.observe(result.latency_ms / 1000)
            return result

        risk = await self.triage(question)
        if risk is not Risk.NONE:
            text = language.crisis if risk is Risk.CRISIS else language.emergency
            yield finish(Result(text, Status(risk.value)))
            return

        query = question
        similarity: float | None = None
        try:
            query = await self._retrieval_query(question, history)
            retrieval_started = time.perf_counter()
            hits, similarity = await self.retrieve(query)
            metrics.RETRIEVAL_LATENCY.observe(time.perf_counter() - retrieval_started)
            if not hits or similarity < self.settings.min_relevance:
                yield finish(Result(language.no_answer, Status.NO_ANSWER, [], query, similarity))
                return

            answer = ""
            released = False
            messages = answer_messages(question, hits, history, language)
            async for token in self.client.chat(messages):
                answer += token
                if released:
                    yield Token(token)
                    continue
                # Hold the first characters back so a refusal token is never shown to the user.
                head = answer.lstrip()
                if head and not NO_ANSWER_TOKEN.startswith(head[: len(NO_ANSWER_TOKEN)]):
                    released = True
                    yield Token(answer)
        except ModelError:
            log.exception("model backend failed")
            yield finish(Result(language.unavailable, Status.ERROR, [], query, similarity))
            return

        if NO_ANSWER_TOKEN in answer or not answer.strip():
            yield finish(Result(language.no_answer, Status.NO_ANSWER, [], query, similarity))
            return
        text, sources = check_citations(answer, hits)
        status = Status.ANSWERED if sources else Status.UNCITED
        yield finish(Result(text, status, sources, query, similarity))

    async def answer(self, question: str, language: Language, history: Sequence[Message] = ()) -> Result:
        async for event in self.stream(question, language, history):
            if isinstance(event, Result):
                return event
        raise RuntimeError("pipeline ended without a result")  # pragma: no cover
