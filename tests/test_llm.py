import json

import httpx
import pytest

from seniorcare.config import Settings
from seniorcare.llm import ModelError, OllamaClient


def client_for(handler) -> OllamaClient:
    return OllamaClient(Settings(_env_file=None), transport=httpx.MockTransport(handler))


def ndjson(*events: dict) -> httpx.Response:
    return httpx.Response(200, text="".join(json.dumps(e) + "\n" for e in events))


async def collect(client: OllamaClient) -> str:
    return "".join([t async for t in client.chat([{"role": "user", "content": "hi"}])])


async def test_chat_streams_content_and_sends_options() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return ndjson({"message": {"content": "Hel"}}, {"message": {"content": "lo"}, "done": True})

    assert await collect(client_for(handler)) == "Hello"
    assert seen["options"]["num_ctx"] == 8192
    assert seen["stream"] is True


@pytest.mark.parametrize(
    "response",
    [
        ndjson({"message": {"content": "cut"}}),  # no final "done"
        ndjson({"error": "model not found"}),
        httpx.Response(500),
        httpx.Response(200, text="not json\n"),
    ],
)
async def test_bad_chat_responses_raise(response: httpx.Response) -> None:
    with pytest.raises(ModelError):
        await collect(client_for(lambda request: response))


async def test_embed_retries_server_errors(monkeypatch) -> None:
    async def no_wait(_: float) -> None:
        pass

    monkeypatch.setattr("seniorcare.llm.asyncio.sleep", no_wait)
    replies = [httpx.Response(503), httpx.Response(200, json={"embeddings": [[1.0]]})]
    assert await client_for(lambda request: replies.pop(0)).embed(["a"]) == [[1.0]]


async def test_embed_does_not_retry_client_errors() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(404)

    with pytest.raises(ModelError):
        await client_for(handler).embed(["a"])
    assert len(calls) == 1


async def test_embed_rejects_wrong_vector_count() -> None:
    with pytest.raises(ModelError, match="unexpected"):
        await client_for(lambda r: httpx.Response(200, json={"embeddings": []})).embed(["a"])
