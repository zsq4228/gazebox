"""Ask Claude which thing inside the gaze box the user most likely means."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass

import numpy as np

from gazebox.capture import encode_png, resize_to_fit

# Claude downsizes images whose long edge is above roughly this; resizing
# ourselves keeps the returned coordinates in a space we know.
MAX_EDGE = 1568
MAX_CANDIDATES = 3
# Models that accept the server-side refusal fallback ("fallbacks": "default").
FALLBACK_MODELS = {
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
    "claude-fable-5-2",
    "claude-fable-5-1",
}
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# How long Claude gets to answer, and how often the request is sent again when it fails in a
# way that may pass. The SDK's own figures are ten minutes and twice: with those a connection
# that stalls leaves "Claude is looking…" up, and the selection's record unfinished, for that long.
# An answer takes a few seconds.
ANSWER_WITHIN_S = 30.0
CONNECT_WITHIN_S = 5.0
RETRIES = 1

SCHEMA = {
    "type": "object",
    "properties": {
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "w": {"type": "integer"},
                    "h": {"type": "integer"},
                },
                "required": ["label", "x", "y", "w", "h"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["candidates"],
    "additionalProperties": False,
}

PROMPT = """\
This image is a crop of a user's screen. The user was looking somewhere inside it \
and pressed a key to select "this". Their gaze was measured with a webcam, which is \
off by a few centimetres, so the target is most likely near the centre of the crop \
but can be anywhere in it.

List up to {n} distinct on-screen things the user most likely meant, most likely \
first. Prefer whole, meaningful units: a whole function or code block rather than \
one line, a whole paragraph, a button, a table cell, an image, an error message. \
Skip empty space and window chrome unless nothing else is visible.

For each, give a short label (what it is, quoting a few words of its visible text) \
and its bounding box in pixel coordinates of this image: x and y of the top-left \
corner, then width w and height h. The image is {w} px wide and {h} px tall, origin \
at the top left.{hint}"""


@dataclass(frozen=True)
class Candidate:
    """A proposed target, in pixel coordinates of the crop that was sent."""

    label: str
    x: int
    y: int
    w: int
    h: int


class SnapError(RuntimeError):
    pass


def build_request(rgb: np.ndarray, model: str, effort: str, hint: str | None = None) -> tuple[dict, float]:
    """Request kwargs for client.beta.messages.create, plus the resize factor used."""
    small, factor = resize_to_fit(rgb, MAX_EDGE)
    h, w = small.shape[:2]
    data = base64.standard_b64encode(encode_png(small)).decode("ascii")
    hint_text = f'\n\nThe user also said: "{hint}"' if hint else ""
    kwargs: dict = {
        "model": model,
        "max_tokens": 16000,
        "output_config": {
            "effort": effort,
            "format": {"type": "json_schema", "schema": SCHEMA},
        },
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": data},
                    },
                    {"type": "text", "text": PROMPT.format(n=MAX_CANDIDATES, w=w, h=h, hint=hint_text)},
                ],
            }
        ],
    }
    if model in FALLBACK_MODELS:
        kwargs["betas"] = [FALLBACK_BETA]
        kwargs["fallbacks"] = "default"
    return kwargs, factor


def parse_candidates(text: str, crop_w: int, crop_h: int, factor: float) -> list[Candidate]:
    """Validate the model's JSON and map boxes back to the full-size crop."""
    try:
        items = json.loads(text)["candidates"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return []
    out: list[Candidate] = []
    for item in items if isinstance(items, list) else []:
        try:
            x, y, w, h = (float(item[k]) / factor for k in ("x", "y", "w", "h"))
            label = str(item.get("label", "")).strip()[:120]
        except (KeyError, TypeError, ValueError):
            continue
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(float(crop_w), x + w), min(float(crop_h), y + h)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        cand = Candidate(label, round(x0), round(y0), round(x1 - x0), round(y1 - y0))
        if cand not in out:
            out.append(cand)
        if len(out) == MAX_CANDIDATES:
            break
    return out


def find_candidates(
    rgb: np.ndarray,
    model: str,
    effort: str = "low",
    hint: str | None = None,
    client=None,
) -> list[Candidate]:
    """Blocking call to Claude. Returns [] on refusal or unusable output.

    What the user can put right comes back as a SnapError: what is wrong
    first, in a few words, then what to do about it.
    """
    try:
        import anthropic
    except ImportError as e:
        from gazebox import config

        raise SnapError(
            f"the anthropic package is not installed. To get it: {config.install_command('anthropic')}"
        ) from e

    client = client or anthropic.Anthropic(
        timeout=anthropic.Timeout(ANSWER_WITHIN_S, connect=CONNECT_WITHIN_S), max_retries=RETRIES
    )
    kwargs, factor = build_request(rgb, model, effort, hint)
    try:
        response = client.beta.messages.create(**kwargs)
    except TypeError as e:
        # With no key and no login the SDK refuses before it sends anything, with a TypeError of its own.
        if "authentication method" not in str(e):
            raise
        raise SnapError("no Claude API credentials. Set ANTHROPIC_API_KEY, or run `ant auth login`.") from e
    except anthropic.AuthenticationError as e:
        raise SnapError("Claude API credentials missing or invalid (set ANTHROPIC_API_KEY)") from e
    except anthropic.RateLimitError as e:
        raise SnapError("Claude API rate limit hit, try again shortly") from e
    except anthropic.APIStatusError as e:
        raise SnapError(f"Claude API error {e.status_code}: {e.message}") from e
    except anthropic.APITimeoutError as e:  # a kind of connection error, so it is caught first
        raise SnapError(f"Claude did not answer within {ANSWER_WITHIN_S:.0f} s. Select again to ask once more.") from e
    except anthropic.APIConnectionError as e:
        raise SnapError("could not reach the Claude API") from e

    if response.stop_reason in ("refusal", "max_tokens"):
        return []
    text = next((b.text for b in response.content if b.type == "text"), None)
    if not text:
        return []
    return parse_candidates(text, rgb.shape[1], rgb.shape[0], factor)
