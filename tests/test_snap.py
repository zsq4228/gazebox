import json

import httpx2 as httpx  # anthropic SDK 2.x is built on httpx2
import numpy as np
import pytest

from gazebox import snap
from gazebox.snap import Candidate, build_request, find_candidates, parse_candidates


def image(w=600, h=400):
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


def test_request_shape_for_default_model():
    kwargs, factor = build_request(image(), "claude-opus-5-5", "low")
    assert factor == 1.0
    assert kwargs["fallbacks"] == "default"
    assert kwargs["betas"] == [snap.FALLBACK_BETA]
    assert kwargs["output_config"]["effort"] == "low"
    assert kwargs["output_config"]["format"]["type"] == "json_schema"
    content = kwargs["messages"][0]["content"]
    assert content[0]["type"] == "image" and content[0]["source"]["media_type"] == "image/png"
    assert "600 px wide and 400 px tall" in content[1]["text"]


def test_no_fallbacks_for_models_without_them():
    kwargs, _ = build_request(image(), "claude-haiku-5-5", "low")
    assert "fallbacks" not in kwargs and "betas" not in kwargs


def test_large_crops_are_downscaled_and_boxes_scaled_back():
    kwargs, factor = build_request(image(3136, 1000), "claude-opus-5-5", "low")
    assert factor == pytest.approx(0.5)
    assert "1568 px wide" in kwargs["messages"][0]["content"][1]["text"]
    cands = parse_candidates(json.dumps({"candidates": [{"label": "fn", "x": 10, "y": 20, "w": 100, "h": 50}]}), 3136, 1000, factor)
    assert cands == [Candidate("fn", 20, 40, 200, 100)]


def test_parse_clamps_drops_and_dedupes():
    text = json.dumps(
        {
            "candidates": [
                {"label": "button", "x": -10, "y": 5, "w": 60, "h": 30},  # clamped
                {"label": "tiny", "x": 5, "y": 5, "w": 2, "h": 2},  # dropped
                {"label": "button", "x": -10, "y": 5, "w": 60, "h": 30},  # duplicate
                {"label": "edge", "x": 580, "y": 380, "w": 100, "h": 100},  # clamped to crop
                {"label": "c", "x": 0, "y": 0, "w": 10, "h": 10},
                {"label": "d", "x": 0, "y": 0, "w": 20, "h": 20},  # over the limit of 3
            ]
        }
    )
    out = parse_candidates(text, 600, 400, 1.0)
    assert [c.label for c in out] == ["button", "edge", "c"]
    assert out[0] == Candidate("button", 0, 5, 50, 30)
    assert out[1] == Candidate("edge", 580, 380, 20, 20)
    assert parse_candidates("not json", 600, 400, 1.0) == []
    assert parse_candidates('{"candidates": "nope"}', 600, 400, 1.0) == []


def fake_client(handler):
    import anthropic

    return anthropic.Anthropic(
        api_key="test-key", http_client=httpx.Client(transport=httpx.MockTransport(handler)), max_retries=0
    )


def message(text, stop_reason="end_turn"):
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": text}] if text is not None else [],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 30},
    }


def test_find_candidates_end_to_end_with_mock_api():
    seen = {}

    def handler(request: httpx.Request):
        seen["url"] = str(request.url)
        seen["beta"] = request.headers.get("anthropic-beta", "")
        seen["body"] = json.loads(request.content)
        payload = {"candidates": [{"label": "def parse()", "x": 100, "y": 80, "w": 300, "h": 120}]}
        return httpx.Response(200, json=message(json.dumps(payload)))

    out = find_candidates(image(), "claude-opus-5-5", "low", client=fake_client(handler))
    assert out == [Candidate("def parse()", 100, 80, 300, 120)]
    assert seen["url"].split("?")[0].endswith("/v1/messages")
    assert snap.FALLBACK_BETA in seen["beta"]
    body = seen["body"]
    assert body["model"] == "claude-opus-5-5"
    assert body["fallbacks"] == "default"
    assert body["output_config"]["format"]["schema"]["required"] == ["candidates"]
    assert "betas" not in body


def test_refusal_and_empty_output_give_no_candidates():
    refusal = fake_client(lambda r: httpx.Response(200, json=message(None, "refusal")))
    assert find_candidates(image(), "claude-opus-5-5", client=refusal) == []


def test_api_errors_become_snap_errors():
    unauthorized = fake_client(
        lambda r: httpx.Response(401, json={"type": "error", "error": {"type": "authentication_error", "message": "bad key"}})
    )
    with pytest.raises(snap.SnapError, match="credentials"):
        find_candidates(image(), "claude-opus-5-5", client=unauthorized)


class NoCredentials:
    """Stands in for a client with no key and no login: the SDK refuses before it sends anything."""

    def __init__(self, error):
        self.beta = self
        self.messages = self
        self.error = error

    def create(self, **kwargs):
        raise self.error


def test_no_credentials_at_all_says_how_to_give_some():
    """The SDK raises a TypeError of its own for this, before any request, and its text is about HTTP headers."""
    sdk_says = TypeError(
        '"Could not resolve authentication method. Expected one of api_key, auth_token, or credentials to be set. '
        'Or for the `Authorization` header to be explicitly omitted"'
    )
    with pytest.raises(snap.SnapError) as e:
        find_candidates(image(), "claude-opus-5-5", client=NoCredentials(sdk_says))
    assert str(e.value) == "no Claude API credentials. Set ANTHROPIC_API_KEY, or run `ant auth login`."
    # Another TypeError is a mistake in gazebox, and is not dressed up as the user's.
    with pytest.raises(TypeError, match="unexpected keyword"):
        find_candidates(image(), "claude-opus-5-5", client=NoCredentials(TypeError("unexpected keyword argument")))


def test_without_the_anthropic_package_the_error_says_how_to_get_it(monkeypatch):
    import sys

    from gazebox import config

    monkeypatch.setitem(sys.modules, "anthropic", None)  # makes `import anthropic` fail
    with pytest.raises(snap.SnapError) as e:
        find_candidates(image(), "claude-opus-5-5")
    assert str(e.value) == f"the anthropic package is not installed. To get it: {config.install_command('anthropic')}"
