"""Command line: ``seniorcare ingest | ask | chat | serve``."""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import sys
import tempfile
from pathlib import Path

from .config import Settings
from .i18n import LANGUAGES, Language, resolve_language
from .index import HybridIndex, IndexNotReadyError, build_index
from .llm import ModelError, OllamaClient
from .pipeline import Pipeline, Result, Status
from .sessions import SessionStore


def speak(text: str, language: Language) -> None:
    """Optional text-to-speech. gTTS sends the text to Google, unlike the rest of the app."""
    try:
        from gtts import gTTS
        from playsound3 import playsound
    except ImportError:
        print("Speech needs the extra packages: pip install -e .[tts]", file=sys.stderr)
        return
    try:
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / "reply.mp3"
            gTTS(text=re.sub(r"\[\d+\]", "", text), lang=language.code).save(str(audio))
            playsound(str(audio))
    except Exception as exc:  # third-party audio stacks raise many unrelated types
        print(f"Could not play speech: {exc}", file=sys.stderr)


def show(result: Result) -> None:
    print(f"\nSeniorCare Ally: {result.text}")
    if result.status is Status.UNCITED:
        print("(This answer cites no source. Please verify it before relying on it.)")
    for source in result.sources:
        print(f"  [{source.id}] {source.title} - {source.section}\n      {source.url}")
    print()


async def _converse(settings: Settings, args: argparse.Namespace) -> None:
    language = resolve_language(args.language)
    client = OllamaClient(settings)
    try:
        pipeline = Pipeline(settings, client, HybridIndex(settings.index_path, settings.embed_model))
        if args.command == "ask":
            show(await pipeline.answer(args.question, language))
            return
        sessions = SessionStore(settings.session_ttl_s, 1, settings.max_history_turns)
        session = sessions.get_or_create(None)
        print(f"SeniorCare Ally ({language.name}). Type 'exit' to quit.\n")
        while True:
            try:
                message = (await asyncio.to_thread(input, "You: ")).strip()
            except EOFError:
                break
            if message.lower() in {"exit", "quit"}:
                break
            if not message:
                continue
            if len(message) > settings.max_message_chars:
                print(f"Please keep messages under {settings.max_message_chars} characters.")
                continue
            result = await pipeline.answer(message, language, list(session.history))
            if result.status in (Status.ANSWERED, Status.UNCITED):
                sessions.record(session, message, result.text)
            show(result)
            if args.speak:
                await asyncio.to_thread(speak, result.text, language)
    finally:
        await client.close()


async def _ingest(settings: Settings) -> None:
    client = OllamaClient(settings)
    try:
        count = await build_index(settings, client)
        print(f"Indexed {count} chunks into {settings.index_path}")
    finally:
        await client.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="seniorcare", description="SeniorCare Ally")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="build the search index from the corpus")
    ask = commands.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    chat = commands.add_parser("chat", help="interactive conversation")
    chat.add_argument("--speak", action="store_true", help="read replies aloud (uses Google TTS)")
    for command in (ask, chat):
        command.add_argument("--language", default="en", help=f"one of: {', '.join(LANGUAGES)}")
    commands.add_parser("serve", help="run the web API and UI")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    settings = Settings()
    log_format = "%(asctime)s %(levelname)s %(name)s %(message)s"
    logging.basicConfig(level=settings.log_level.upper(), format=log_format)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    try:
        if args.command == "serve":
            import uvicorn

            from .api import create_app

            loopback = settings.host in ("127.0.0.1", "localhost", "::1")
            if not loopback and settings.api_key is None:
                logging.warning("Listening beyond localhost without SC_API_KEY: this port is open to anyone")
            uvicorn.run(create_app(settings), host=settings.host, port=settings.port, access_log=False)
        elif args.command == "ingest":
            asyncio.run(_ingest(settings))
        else:
            asyncio.run(_converse(settings, args))
    except (IndexNotReadyError, ModelError, ValueError) as exc:
        sys.exit(f"Error: {exc}")
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
