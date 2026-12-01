"""Minimal OpenAI-compatible chat client for free-tier providers, with an on-disk cache.

Agents are named "provider:model", e.g. "groq:llama-3.3-70b-versatile", "claude:sonnet" or
"claude:opus@high" (an effort level after @).
The "claude" provider runs the local Claude Code CLI headless (no tools, minimal system prompt),
so it uses the logged-in Claude subscription. It has no temperature knob; repeated draws use the
model's default sampling.
Keys come from the environment or a .env file in the project root (never committed).
"""
import hashlib
import json
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"

PROVIDERS = {
    "github": ("https://models.github.ai/inference", "GITHUB_MODELS_TOKEN"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "cerebras": ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}


def _load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip().strip('"'))


_load_env()


def chat(agent, messages, temperature=0.7, max_tokens=600, sample=0, retries=6):
    """One completion. `sample` makes repeated draws at the same prompt cache separately."""
    provider, model = agent.split(":", 1)
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    key = hashlib.sha1(json.dumps([agent, payload, sample], sort_keys=True).encode()).hexdigest()
    path = CACHE / provider / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())["text"]
    usage = None
    if provider == "fake":
        text = _fake(model, messages, sample)
    elif provider == "claude":
        text, usage = _claude(model, messages)
    else:
        base, env_var = PROVIDERS[provider]
        token = os.environ.get(env_var)
        if not token:
            raise RuntimeError(f"set {env_var} in .env to use {provider}")
        text = _post(f"{base}/chat/completions", token, payload, retries)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"agent": agent, "payload": payload, "sample": sample, "text": text, "usage": usage}))
    return text


CLAUDE_SYSTEM = "You are a careful expert. Answer the user's question directly."
_LIMIT_WORDS = ("limit", "rate", "overloaded", "429", "529", "capacity")


def _claude(model, messages, retries=8):
    """One single-turn call through `claude -p`. Retries with long waits on usage or rate limits."""
    prompt = messages[-1]["content"]
    model, _, effort = model.partition("@")  # e.g. "opus@high"
    cmd = ["claude", "-p", "--model", model, "--output-format", "json", "--no-session-persistence",
           "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands",
           "--system-prompt", CLAUDE_SYSTEM] + (["--effort", effort] if effort else [])
    workdir = tempfile.gettempdir()
    for attempt in range(retries):
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=workdir, timeout=900)
        try:
            out = json.loads(proc.stdout)
        except json.JSONDecodeError:
            out = {"is_error": True, "result": proc.stdout[-500:] + proc.stderr[-500:]}
        if not out.get("is_error") and proc.returncode == 0:
            return out.get("result") or "", {"usage": out.get("usage"), "models": list(out.get("modelUsage", {}))}
        # A refusal is a terminal outcome of this prompt, not a transient failure. Record it and
        # move on, so the dataset carries documented missing values instead of silent retries.
        if out.get("stop_reason") == "refusal":
            return "", {"refusal": True, "usage": out.get("usage")}
        msg = str(out.get("result", ""))
        if attempt < retries - 1:
            wait = 600 if any(w in msg.lower() for w in _LIMIT_WORDS) else 20 * (attempt + 1)
            time.sleep(wait)
            continue
        raise RuntimeError(f"claude -p failed: {msg[:300]}")


def _post(url, token, payload, retries):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {
        "Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read())["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(min(60, 2 ** attempt * 2))
                continue
            raise


def _fake(model, messages, sample):
    """Deterministic stand-in for tests: answers from a hash of the prompt."""
    h = int(hashlib.sha1(f"{model}{messages[-1]['content']}{sample}".encode()).hexdigest(), 16)
    return f"Some reasoning.\nAnswer: {'ABCD'[h % 4]}\nConfidence: {50 + h % 50}"
