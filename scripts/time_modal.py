"""Time the DEPLOYED fine-tuned model on Modal: cold start, warm latency, speed.

    uv run python scripts/time_modal.py

Unlike `modal run modal_app/inference.py`, this calls the deployed app (the
one Cloud Run uses), so GPU memory snapshots are in play. `modal run` starts
a temporary copy of the app, and Modal turns snapshots off for those.

Reads MODAL_INFERENCE_URL and MODAL_API_KEY from .env, the same values that
scripts/deploy_cloudrun.sh copies to Cloud Run.

1. A one-word reply. If the model has been idle for more than 3 minutes
   (the scaledown window), this is the cold-start time.
2. The same call again: the warm round trip.
3. A fixed 512-token reply (ignore_eos), which gives tokens per second.
   A match's slowest call writes a few hundred tokens, so this shows how
   much of a ~40s call is generation speed.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

from dotenv import load_dotenv

LORA_NAME = "cv-guestimator"  # modal_app/inference.py LORA_NAME


def _call(url: str, key: str, content: str, max_tokens: int, ignore_eos: bool = False):
    payload = {
        "model": LORA_NAME,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if ignore_eos:
        payload["ignore_eos"] = True  # vLLM extra: always write max_tokens tokens
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=20 * 60) as response:
        body = json.load(response)
    return time.monotonic() - started, body


def main() -> None:
    load_dotenv()
    base = os.environ.get("MODAL_INFERENCE_URL", "").rstrip("/")
    key = os.environ.get("MODAL_API_KEY", "")
    if not base or not key:
        sys.exit("Set MODAL_INFERENCE_URL and MODAL_API_KEY in .env first.")
    if not base.endswith("/v1"):
        base += "/v1"
    url = base + "/chat/completions"
    print(f"endpoint: {url}")

    try:
        print("1/3 first call (cold start if idle > 3 min)... waiting")
        first, body = _call(url, key, "Reply with the single word: ok", 16)
        print(f"    {first:.1f}s  reply={body['choices'][0]['message']['content']!r}")

        warm, _ = _call(url, key, "Reply with the single word: ok", 16)
        print(f"2/3 warm round trip: {warm:.1f}s")

        gen, body = _call(
            url,
            key,
            "List common software engineering skills, one per line, each with a short description.",
            512,
            ignore_eos=True,
        )
        tokens = body.get("usage", {}).get("completion_tokens") or 512
        print(f"3/3 {tokens} tokens in {gen:.1f}s = {tokens / max(gen - warm, 0.1):.0f} tokens/s")
    except urllib.error.HTTPError as err:
        sys.exit(f"HTTP {err.code}: {err.read().decode(errors='replace')[:500]}")

    print()
    print(f"cold/first: {first:.1f}s   warm: {warm:.1f}s   speed: {tokens / max(gen - warm, 0.1):.0f} tok/s")


if __name__ == "__main__":
    main()
