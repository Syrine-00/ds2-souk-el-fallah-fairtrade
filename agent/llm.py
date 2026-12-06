"""The agent's LLM: Groq (cloud, free API key) OR Ollama (runs on this computer, no account).

Choose in .env:
  LLM_PROVIDER=ollama   OLLAMA_MODEL=llama3.2:3b        (Ollama app installed + model pulled)
  LLM_PROVIDER=groq     GROQ_API_KEY=...  GROQ_MODEL=llama-3.3-70b-versatile

The LLM is used in EVERY run, by two nodes:
  - intake:  reads the farmer's message (Darja / French) and extracts product, quantity, governorate, acidity
  - explain: writes the final decision for the farmer (French + one sentence of Darja)

It never decides prices, verdicts or transactions: those come from the ML model, the MCP tools and the
smart contract. Both providers are called with the same function, so the graph does not care which one runs.
Ollama is called through its local HTTP API with Python's standard library (no extra package).
"""
import json
import os
import urllib.error
import urllib.request

DEFAULTS = {"groq": "llama-3.3-70b-versatile", "ollama": "llama3.2:3b"}


class LLMError(RuntimeError):
    pass


def provider():
    name = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if name not in DEFAULTS:
        raise LLMError(f"LLM_PROVIDER must be 'groq' or 'ollama', not '{name}'")
    return name


def model_name():
    name = provider()
    return os.getenv(f"{name.upper()}_MODEL") or DEFAULTS[name]


def describe():
    return f"{provider()} / {model_name()}"


def _ask_groq(messages, json_mode, max_tokens):
    from groq import Groq  # official Groq SDK

    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise LLMError("GROQ_API_KEY is empty in .env")
    extra = {"response_format": {"type": "json_object"}} if json_mode else {}
    response = Groq(api_key=key, timeout=30).chat.completions.create(
        model=model_name(), messages=messages, temperature=0, max_tokens=max_tokens, **extra)
    return response.choices[0].message.content


def _ask_ollama(messages, json_mode, max_tokens):
    url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
    body = {"model": model_name(), "messages": messages, "stream": False,
            "options": {"temperature": 0, "num_predict": max_tokens}}
    if json_mode:
        body["format"] = "json"  # Ollama forces a valid JSON answer
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=180) as response:  # a laptop CPU can be slow
            return json.loads(response.read())["message"]["content"]
    except urllib.error.HTTPError as exc:  # e.g. 404 = model not pulled
        raise LLMError(f"Ollama answered {exc.code}: {exc.read().decode(errors='ignore')[:200]}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"Ollama is not reachable at {url}: is the Ollama app running?") from exc


def ask_llm(system_prompt, user_prompt, json_mode=False, max_tokens=400):
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    ask = _ask_groq if provider() == "groq" else _ask_ollama
    text = ask(messages, json_mode, max_tokens)
    if not json_mode:
        return text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError(f"The LLM did not return JSON: {text[:200]}") from exc
