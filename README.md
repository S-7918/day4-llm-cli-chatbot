# Day 4: Streaming CLI Chatbot & Cost Logger

A command-line AI chat assistant built in Python featuring real-time streaming responses, multi-turn conversation history, exponential backoff retry handling for transient HTTP `429` and `5xx` errors, and automatic per-turn token/cost logging to CSV.

## Features

- **Streaming CLI Output:** Prints assistant tokens in real time as they arrive.
- **Conversation Memory:** Maintains session history across turns for context-aware replies.
- **Resilient Retries:** Automatically retries HTTP `429` and `5xx` errors using exponential backoff with jitter.
- **Token & Cost Logging:** Appends `timestamp`, `model`, `input_tokens`, `output_tokens`, and `estimated_cost_usd` to `cost_log.csv` after every turn.
- **Environment Security:** Loads `LLM_API_KEY` from `.env` via `python-dotenv`.

## Setup & Usage

1. **Create and activate a virtual environment:**

```powershell
uv venv
.venv\Scripts\Activate.ps1
