"""Ask the guarded RAG medical chatbot from the command line.

    python scripts/ask.py "What are the symptoms of asthma?"
    python scripts/ask.py --chat
    python scripts/ask.py --chat --trace
    python scripts/ask.py --debug "What causes anemia?"
    python scripts/ask.py --baseline --chat  # older BM25/extractive baseline

RAG uses native Hugging Face PubMedBERT retrieval, MedCPT reranking,
and Groq or optional Ollama text generation. All answers still pass through GuardedChatbot.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guardrails import GuardedChatbot  # noqa: E402


DEFAULT_LANGUAGE_MODEL = "huggingface.co/unsloth/Qwen3.5-4B-GGUF:latest"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


def build_chatbot(*, baseline: bool = False, model: str = DEFAULT_LANGUAGE_MODEL,
                  timeout: float = 600.0, provider: str = "ollama") -> GuardedChatbot:
    """Build the guarded application once, then reuse it for every chat turn.

    The generator is supplied through the existing Generator interface, so a
    cloud generator can replace Ollama later without changing the guardrails.
    """
    if baseline:
        return GuardedChatbot.from_config()

    # Import these only in RAG mode so the baseline remains independently usable.
    from guardrails.generation import OllamaGenerator
    from retrieval.fast_pubmedbert import FastPubMedBERTRetriever as PubMedBERTRetriever

    try:
        retriever = PubMedBERTRetriever()
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "Native PubMedBERT index not found in data/index/pubmedbert_native/. "
            "If data/chunks/chunks.jsonl is present, run python scripts/build_rag_index.py. "
            "Run ingestion only if the source chunks are missing."
        ) from exc

    if provider == "groq":
        from guardrails.cloud_generation import GroqGenerator
        selected = DEFAULT_GROQ_MODEL if model == DEFAULT_LANGUAGE_MODEL else model
        generator = GroqGenerator(model=selected, timeout=timeout)
    elif provider == "ollama":
        generator = OllamaGenerator(model=model, timeout=timeout)
    else:
        raise ValueError("provider must be groq or ollama")
    # from_config loads the existing classifier, MedCPT reranker, policy,
    # retrieval gate, output checker, audit logger, and history handling.
    return GuardedChatbot.from_config(retriever=retriever, generator=generator)


def print_debug(debug: dict) -> None:
    print("\n--- debug ---")
    for key, value in debug.items():
        if value in (None, [], {}, ""):
            continue
        if key == "llm_draft":
            print(f"llm_draft:\n  {value}")
        elif key == "dropped_sentences":
            print("dropped_sentences:")
            for dropped in value:
                print(f"  [{dropped['reason']}] {dropped['sentence']}")
        elif isinstance(value, dict):
            print(f"{key}:")
            for name, field in value.items():
                print(f"  {name}: {field}")
        else:
            print(f"{key}: {value}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Guarded medical RAG chat (local Ollama or cloud Groq)")
    ap.add_argument("question", nargs="?", help="a single question, or an initial question for --chat")
    ap.add_argument("--chat", action="store_true", help="keep one chatbot running for multiple turns")
    ap.add_argument("--trace", action="store_true", help="show decision and latency trace")
    ap.add_argument("--debug", action="store_true", help="show guardrail decisions and blocked output")
    ap.add_argument("--baseline", action="store_true", help="use original BM25 + extractive generator")
    ap.add_argument("--provider", choices=("ollama", "groq"),
                    default=os.environ.get("MEDICAL_LLM_PROVIDER", "ollama"),
                    help="select local Ollama or cloud Groq (default: ollama)")
    ap.add_argument("--model", default=DEFAULT_LANGUAGE_MODEL,
                    help="generation model ID (defaults to Qwen for Ollama or GPT-OSS 120B for Groq)")
    ap.add_argument("--timeout", type=float, default=None, help="generation timeout in seconds")
    args = ap.parse_args()

    if not args.chat and not args.question:
        ap.error("give a question or use --chat")
    if args.timeout is not None and args.timeout <= 0:
        ap.error("--timeout must be positive")

    try:
        timeout = args.timeout if args.timeout is not None else (90.0 if args.provider == "groq" else 600.0)
        bot = build_chatbot(baseline=args.baseline, model=args.model,
                            timeout=timeout, provider=args.provider)
    except (FileNotFoundError, ValueError) as exc:
        ap.exit(2, f"Setup error: {exc}\n")

    history: list[dict] = []
    question = args.question
    while True:
        if question is None:
            try:
                question = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
        if not question:
            break

        # One GuardedChatbot handles every turn, preserving safety and context.
        try:
            response = bot.ask(question, history=list(history))
        except RuntimeError as exc:
            from guardrails.groq_reliability import GroqProviderError
            if isinstance(exc, GroqProviderError) and args.chat:
                print(f"Generation error: {exc}", file=sys.stderr)
                question = None
                continue
            ap.exit(1, f"Generation error: {exc}\n")
        print(f"[{response.action.value}]\n\n{response.text}")
        if args.debug:
            print_debug(response.debug)
        if args.trace:
            print("\n" + json.dumps(response.trace.to_dict(), indent=2))

        if not args.chat:
            break
        history.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": response.text},
        ])
        question = None


if __name__ == "__main__":
    main()
