"""Calls to the free Groq API with strict JSON-schema (structured) output."""
import json
import os
import time

import httpx
from groq import Groq

_client = None
_last_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _object(**properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


STRING = {"type": "string"}
BOOL = {"type": "boolean"}

ROUTER_SCHEMA = _object(
    standalone_question=STRING,
    is_follow_up=BOOL,
    wants_images=BOOL,
    wants_more_images=BOOL,
    image_query=STRING,
)

ANSWER_SCHEMA = _object(
    answer_found=BOOL,
    title=STRING,
    answer=STRING,
    key_points={"type": "array", "items": STRING},
    source_numbers={"type": "array", "items": {"type": "integer"}},
    image_numbers={"type": "array", "items": {"type": "integer"}},
)


def pop_last_usage():
    global _last_usage
    u = dict(_last_usage)
    _last_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    return u


def _make_client(direct=False):
    proxy_vals = " ".join(os.getenv(k, "") for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"))
    use_direct = direct or ("127.0.0.1" in proxy_vals) or ("localhost" in proxy_vals)
    http_client = httpx.Client(trust_env=not use_direct, timeout=60.0)
    return Groq(http_client=http_client)


def ask_json(model, system, user, schema, max_tokens=1200):
    global _client, _last_usage
    if _client is None:
        _client = _make_client()
    for attempt in (1, 2, 3):
        try:
            response = _client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                temperature=0.15,
                max_completion_tokens=max_tokens,
                reasoning_effort="low",
                response_format={"type": "json_schema", "json_schema": {
                    "name": "result", "strict": True, "schema": schema}},
            )
            usage = getattr(response, "usage", None)
            if usage is not None:
                _last_usage = {
                    "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                    "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
                    "total_tokens": getattr(usage, "total_tokens", 0) or 0,
                }
            else:
                _last_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            return json.loads(response.choices[0].message.content)
        except Exception as error:
            if getattr(error, "status_code", None) in (401, 403, 404, 429):
                raise
            # Recreate client directly (bypassing stale localhost proxy tunnels) on connection/DNS errors
            msg = str(error).lower()
            if any(w in msg for w in ("tunnel", "no such host", "connection", "timeout", "proxy")):
                _client = _make_client(direct=True)
                time.sleep(0.4)
            if attempt == 3:
                raise
