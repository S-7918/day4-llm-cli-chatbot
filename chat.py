import csv
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)
from openai import APIStatusError, InternalServerError, OpenAI, RateLimitError

load_dotenv()

COST_LOG_PATH = Path("cost_log.csv")
MAX_RETRIES = 4
BASE_BACKOFF_SECONDS = 1.0

# Price per 1 million tokens (USD)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.075, 0.30),
    "openai/gpt-oss-120b": (0.15, 0.60),
}
DEFAULT_PRICING_PER_1M = (0.075, 0.30)


def is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, (RateLimitError, InternalServerError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code == 429 or (500 <= exc.status_code < 600)
    return False


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, DEFAULT_PRICING_PER_1M)
    return (input_tokens / 1_000_000) * in_rate + (output_tokens / 1_000_000) * out_rate


def log_usage(model: str, input_tokens: int, output_tokens: int, cost_usd: float) -> None:
    file_exists = COST_LOG_PATH.exists() and COST_LOG_PATH.stat().st_size > 0
    with COST_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "model", "input_tokens", "output_tokens", "estimated_cost_usd"])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(),
            model,
            input_tokens,
            output_tokens,
            f"{cost_usd:.8f}",
        ])


def stream_with_retry(
    client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
) -> tuple[str, int, int]:
    for attempt in range(MAX_RETRIES + 1):
        chunks_text: list[str] = []
        input_tokens = 0
        output_tokens = 0
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=messages,
                stream=True,
                stream_options={"include_usage": True},
            )
            for chunk in stream:
                if getattr(chunk, "usage", None) is not None:
                    input_tokens = chunk.usage.prompt_tokens
                    output_tokens = chunk.usage.completion_tokens
                if getattr(chunk, "choices", None):
                    delta = chunk.choices[0].delta.content
                    if delta:
                        print(delta, end="", flush=True)
                        chunks_text.append(delta)
            print()
            return "".join(chunks_text), input_tokens, output_tokens
        except Exception as exc:
            if chunks_text:
                print()
            if attempt < MAX_RETRIES and is_retryable_error(exc):
                sleep_for = BASE_BACKOFF_SECONDS * (2 ** attempt) + random.uniform(0, 0.25)
                print(f"\n[Transient error: {exc}. Retrying in {sleep_for:.1f}s (attempt {attempt + 1}/{MAX_RETRIES})...]")
                time.sleep(sleep_for)
                continue
            raise RuntimeError(f"API call failed after {attempt + 1} attempt(s): {exc}") from exc

    raise RuntimeError("Exceeded maximum retry attempts.")


def main() -> None:
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    model = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")

    if not api_key:
        raise SystemExit("Missing LLM_API_KEY in .env")

    client = OpenAI(api_key=api_key, base_url=base_url, max_retries=0)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": "You are a helpful, concise CLI assistant."}
    ]
    session_cost = 0.0

    print(f"CLI Chatbot ({model}) — type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting chat.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        messages.append({"role": "user", "content": user_input})

        print("Assistant: ", end="", flush=True)
        try:
            reply_text, in_tok, out_tok = stream_with_retry(client, model, messages)
        except RuntimeError as err:
            print(f"\n[Error] {err}")
            messages.pop()
            continue

        messages.append({"role": "assistant", "content": reply_text})

        call_cost = estimate_cost(model, in_tok, out_tok)
        session_cost += call_cost
        log_usage(model, in_tok, out_tok, call_cost)
        print(
            f"[Tokens: in={in_tok}, out={out_tok} | Cost: ${call_cost:.6f} | Session total: ${session_cost:.6f}]\n"
        )


if __name__ == "__main__":
    main()