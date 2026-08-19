from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nsfcot.logic import Atom
from nsfcot.parsing import parse_atoms as _strict_parse_atoms
from nsfcot.parsing import PARSER_PROMPT, Parser, parse_atoms
from method_rule_parser.rule_parser import RuleParser

DEFAULT_BASE = "https://api.groq.com/openai/v1"
CACHE_PATH = Path(__file__).parent / ".parse_cache.json"


class LLMParser(Parser):

    def __init__(
        self,
        model: str = "openai/gpt-oss-120b",
        base_url: str = DEFAULT_BASE,
        api_key_env: str = "GROQ_API_KEY",
        max_calls: int = 900,
        cache_path: Optional[Path] = None,
        timeout: float = 60.0,
        max_retries: int = 6,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env, "")
        if not self.api_key:
            raise RuntimeError(f"{api_key_env} is not set")
        self.max_calls = max_calls
        self.timeout = timeout
        self.max_retries = max_retries
        self.cache_path = Path(cache_path) if cache_path else CACHE_PATH
        self.cache = {}
        if self.cache_path.exists():
            try:
                self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                self.cache = {}
        self._fallback = RuleParser()
        self.n_api = 0
        self.n_cache = 0
        self.n_fallback = 0
        self.n_empty = 0
        self.n_malformed = 0
        self.n_salvaged = 0
        self.last_error = ""
        self._dirty = 0

    def _key(self, sentence: str) -> str:
        h = hashlib.sha256(f"{self.model}\x00{sentence}".encode("utf-8"))
        return h.hexdigest()[:32]

    def _flush(self, force: bool = False) -> None:
        if self._dirty and (force or self._dirty >= 10):
            tmp = self.cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.cache), encoding="utf-8")
            tmp.replace(self.cache_path)
            self._dirty = 0

    def _post(self, sentence: str) -> Optional[str]:
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "user",
                          "content": PARSER_PROMPT.format(sentence=sentence)}],
            "temperature": 0,
            "max_tokens": 512,
            "reasoning_effort": "low",
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body,
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json",
                     "User-Agent": "nsfcot-eval/1.0"},
        )
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    d = json.loads(r.read().decode("utf-8"))
                ch = d["choices"][0]
                text = ch["message"].get("content") or ""
                if not text.strip():
                    self.last_error = (
                        f"empty content (finish_reason={ch.get('finish_reason')})")
                    return None
                return text
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 529):
                    wait = delay
                    ra = e.headers.get("Retry-After") if e.headers else None
                    if ra:
                        try:
                            wait = max(wait, float(ra))
                        except ValueError:
                            pass
                    if e.code == 429 and attempt >= self.max_retries - 2:
                        self.last_error = "429 quota exhausted"
                        return None
                    print(f"    [{e.code}] backing off {wait:.0f}s", flush=True)
                    time.sleep(wait)
                    delay = min(delay * 2, 60.0)
                    continue
                self.last_error = f"HTTP {e.code}: {e.read()[:200]!r}"
                return None
            except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
        return None

    def preflight(self) -> None:
        if self._post("The Eiffel Tower is in Paris") is None:
            raise RuntimeError(
                f"parser endpoint unusable ({self.base_url}, {self.model}): "
                f"{self.last_error or 'unknown error'}")
        self.n_api += 1

    def _tolerant_atoms(self, text: str) -> List[Atom]:
        atoms, bad = [], 0
        for line in text.splitlines():
            line = line.strip()
            if not line or line.lower() == "none":
                continue
            try:
                atoms.extend(_strict_parse_atoms([line]))
            except ValueError:
                bad += 1
        if bad:
            self.n_malformed += bad
            if atoms:
                self.n_salvaged += 1
        return atoms

    def parse(self, sentence: str) -> List[Atom]:
        key = self._key(sentence)
        if key in self.cache:
            self.n_cache += 1
            atoms = self._tolerant_atoms(self.cache[key])
            if not atoms:
                self.n_empty += 1
            return atoms

        if self.n_api >= self.max_calls:
            self.n_fallback += 1
            return self._fallback.parse(sentence)

        text = self._post(sentence)
        if text is None:
            self.n_fallback += 1
            return self._fallback.parse(sentence)
        self.n_api += 1

        self.cache[key] = text
        self._dirty += 1
        self._flush()
        atoms = self._tolerant_atoms(text)
        if not atoms:
            self.n_empty += 1
            return self._fallback.parse(sentence)
        return atoms

    def parse_report(self) -> str:
        self._flush(force=True)
        total = self.n_api + self.n_cache + self.n_fallback
        return (f"parser={self.model} calls={self.n_api} cached={self.n_cache} "
                f"rule-fallback={self.n_fallback} no-atom={self.n_empty} "
                f"off-grammar-lines={self.n_malformed} salvaged={self.n_salvaged} "
                f"total={total}")


if __name__ == "__main__":
    p = LLMParser(model=os.environ.get("PARSER_MODEL", "openai/gpt-oss-120b"))
    for s in ["a wildfire changes an ecosystem drastically",
              "Fire is a natural part of forest ecosystems.",
              "Fluoride decreases tooth decay.",
              "Therefore fire is a natural part of forest ecosystems."]:
        print(f"{s!r:70} -> {[str(a) for a in p.parse(s)]}")
    print(p.parse_report())
