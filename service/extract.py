"""Structured field extraction (P1).

Prompt the model to return a JSON object for a given field schema, then parse it ROBUSTLY — models
wrap JSON in prose or ```json fences and sometimes use single quotes. The result is constrained to
exactly the requested keys (missing -> None), so downstream code gets a stable shape regardless of
what the model emits. `stream_fn` is injected (backend-agnostic, testable).
"""
import json
import re
from typing import Callable, List, Tuple

_SYS = ("Извлеки из документа значения указанных полей и верни СТРОГО ОДИН JSON-объект с этими "
        "ключами. Значения бери из текста; если поля нет — используй null. Без пояснений и текста "
        "вокруг JSON.")


def _norm_fields(fields) -> List[Tuple[str, str]]:
    if isinstance(fields, dict):
        return [(str(k), str(v)) for k, v in fields.items()]
    out = []
    for f in fields:
        if isinstance(f, (tuple, list)):
            out.append((str(f[0]), str(f[1]) if len(f) > 1 else str(f[0])))
        else:
            out.append((str(f), str(f)))
    return out


def extract_json(text: str):
    """Best-effort: pull the first balanced {...} object out of model output. None on failure."""
    if not text:
        return None
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)   # strip a code fence if present
    if m:
        text = m.group(1)
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                cand = text[start:i + 1]
                for attempt in (cand, cand.replace("'", '"')):   # tolerate single quotes
                    try:
                        return json.loads(attempt)
                    except Exception:
                        continue
                return None
    return None


def extract_fields(stream_fn: Callable, text: str, fields, *, system: str = None,
                   max_tokens: int = 500) -> dict:
    """Return {key: value|None} for exactly the requested `fields` (list of key, (key,desc), or
    {key:desc}). Robust to prose/fences/single-quotes and missing/extra keys."""
    norm = _norm_fields(fields)
    keys = [k for k, _ in norm]
    spec = "\n".join(f'- "{k}": {d}' for k, d in norm)
    q = f"Верни JSON с ключами:\n{spec}"
    out = "".join(stream_fn(system or _SYS, text, q, max_tokens))
    data = extract_json(out) or {}
    return {k: (data.get(k) if isinstance(data, dict) else None) for k in keys}
