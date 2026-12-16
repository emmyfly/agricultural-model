"""Thin client for an OpenAI-compatible chat endpoint (llama.cpp's llama-server)."""
import requests

import config


class LLMError(RuntimeError):
    """Raised when the language model backend is unreachable or returns a bad response."""


def chat(messages, max_tokens=None, temperature=None):
    try:
        response = requests.post(
            config.LLM_URL,
            json={
                "messages": messages,
                "max_tokens": max_tokens or config.MAX_TOKENS,
                "temperature": config.TEMPERATURE if temperature is None else temperature,
            },
            timeout=config.LLM_TIMEOUT,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
    except requests.RequestException as e:
        raise LLMError(f"Language model unavailable at {config.LLM_URL}: {e}") from e
    except (KeyError, IndexError, ValueError) as e:
        raise LLMError(f"Unexpected response from language model: {e}") from e


def build_messages(system_prompt, history, user_content):
    """Assemble the prompt: system prompt + the last N exchanges + the new user message."""
    keep = config.MAX_HISTORY_TURNS * 2
    recent = history[-keep:] if keep > 0 else []
    return [{"role": "system", "content": system_prompt}, *recent, {"role": "user", "content": user_content}]
