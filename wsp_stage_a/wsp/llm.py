"""Provider-agnostic LLM client with disk cache, rate limiting and retry/backoff.

  gemini : google-genai SDK, key in GEMINI_API_KEY (or GOOGLE_API_KEY)
  openai : any OpenAI-compatible server, e.g. llama.cpp llama-server (--base-url .../v1)
  mock   : offline stand-in (see wsp/mock.py) for testing the harness
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Callable, Optional

DEFAULT_GEMINI_MODEL = os.environ.get("WSP_GEMINI_MODEL", "gemini-2.5-flash")  # change with --model
DEFAULT_LOCAL_URL = os.environ.get("WSP_LOCAL_URL", "http://10.1.1.210:8000/v1")
DEFAULT_LOCAL_MODEL = os.environ.get("WSP_LOCAL_MODEL", "qwen3-next-80b")

_RETRY_HINTS = ("429", "RESOURCE_EXHAUSTED", "rate limit", "503", "UNAVAILABLE", "overloaded", "timed out", "timeout")


class LLM:
    def __init__(
        self,
        provider: str,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        rpm: float = 10.0,
        max_tokens: int = 16000,
        cache_dir: str = ".wsp_cache",
        mock_fn: Optional[Callable[[str], str]] = None,
    ):
        self.provider = provider
        self.model = "mock" if provider == "mock" else (model or (DEFAULT_GEMINI_MODEL if provider == "gemini" else DEFAULT_LOCAL_MODEL))
        self.base_url = base_url or DEFAULT_LOCAL_URL
        self.min_interval = 60.0 / rpm if rpm > 0 else 0.0
        self.max_tokens = max_tokens
        self.cache_dir = cache_dir
        self.mock_fn = mock_fn
        self._last = 0.0
        self._client = None
        self.calls = 0
        self.cache_hits = 0
        if provider != "mock":
            os.makedirs(cache_dir, exist_ok=True)

    # ------------------------------------------------------------------ public
    def complete(self, prompt: str, system: Optional[str] = None, temperature: float = 0.0, sample_idx: int = 0) -> str:
        if self.provider == "mock":
            assert self.mock_fn is not None, "mock provider needs mock_fn"
            return self.mock_fn(prompt)
        key = hashlib.sha256(
            json.dumps([self.provider, self.model, self.base_url, system, prompt, temperature, sample_idx, self.max_tokens]).encode()
        ).hexdigest()
        path = os.path.join(self.cache_dir, key + ".json")
        if os.path.exists(path):
            self.cache_hits += 1
            with open(path) as f:
                return json.load(f)["text"]
        text = self._with_retries(prompt, system, temperature)
        with open(path, "w") as f:
            json.dump({"model": self.model, "text": text}, f)
        return text

    # ---------------------------------------------------------------- internals
    def _with_retries(self, prompt, system, temperature, tries: int = 7) -> str:
        for i in range(tries):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                self.calls += 1
                return self._call(prompt, system, temperature)
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if i < tries - 1 and any(h.lower() in msg.lower() for h in _RETRY_HINTS):
                    delay = min(90, 4 * 2**i)
                    print(f"  [llm] transient error ({msg[:80]}...), retrying in {delay}s")
                    time.sleep(delay)
                    continue
                raise
        raise RuntimeError("unreachable")

    def _call(self, prompt, system, temperature) -> str:
        if self.provider == "gemini":
            from google import genai
            from google.genai import types

            if self._client is None:
                key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
                if not key:
                    raise RuntimeError("set GEMINI_API_KEY (free key from Google AI Studio)")
                self._client = genai.Client(api_key=key)
            cfg = types.GenerateContentConfig(
                system_instruction=system, temperature=temperature, max_output_tokens=self.max_tokens
            )
            resp = self._client.models.generate_content(model=self.model, contents=prompt, config=cfg)
            return resp.text or ""
        if self.provider == "openai":
            from openai import OpenAI

            if self._client is None:
                self._client = OpenAI(base_url=self.base_url, api_key=os.environ.get("OPENAI_API_KEY", "sk-local"), timeout=1800)
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
            r = self._client.chat.completions.create(
                model=self.model, messages=msgs, temperature=temperature, max_tokens=self.max_tokens
            )
            return r.choices[0].message.content or ""
        raise ValueError(self.provider)


def add_llm_args(ap):
    ap.add_argument("--provider", choices=["gemini", "openai", "mock"], default="gemini")
    ap.add_argument("--model", default=None, help="model name (gemini: see AI Studio; openai: server alias)")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint, e.g. http://10.1.1.210:8000/v1")
    ap.add_argument("--rpm", type=float, default=10.0, help="max requests/minute (free tiers are low; 0 = unlimited)")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--cache-dir", default=".wsp_cache")
