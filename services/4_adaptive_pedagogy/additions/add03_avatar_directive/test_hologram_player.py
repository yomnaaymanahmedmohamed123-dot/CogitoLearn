"""Static checks for hologram_player.html (offline Pepper's-ghost player).

Run:  python -m pytest test_hologram_player.py -q
These guard the bridge contract between to_hologram_payload() and the
player: embedded payloads identical to demo_directives.json, four views
with heads pointing inward, pure-black background, no external resources
(offline), every emotion/gesture of the contract handled, Arabic-voice
TTS with pause_after_ms honoured in sequence playback.
"""

import json
import re
from pathlib import Path

from avatar_directive import AvatarEmotion, AvatarGesture

HERE = Path(__file__).resolve().parent
HTML = (HERE / "hologram_player.html").read_text(encoding="utf-8")


def _embedded_payloads() -> dict:
    match = re.search(r"const PAYLOADS=(\{.*?\n\});", HTML, re.S)
    assert match, "embedded PAYLOADS block not found"
    return json.loads(match.group(1))


def test_embedded_payloads_match_demo_directives():
    demo = json.loads((HERE / "demo_directives.json").read_text(encoding="utf-8"))
    assert _embedded_payloads() == demo
    assert len(demo) == 6


def test_payloads_carry_pyramid_contract():
    for payload in _embedded_payloads().values():
        assert payload["pyramid"] == {
            "background": "#000000",
            "views": 4,
            "rotations_deg": [0, 90, 180, 270],
        }
        assert payload["tts"]["language"] == "ar-EG"
        assert payload["text"].strip()


def test_four_views_heads_point_inward():
    # South/bottom upright, north/top 180, west/left 90, east/right 270:
    # every head toward the pyramid centre, so each reflection is upright.
    assert re.search(r"#v0\{bottom:0;left:31%\}", HTML)
    assert re.search(r"#v180\{top:0;left:31%;transform:rotate\(180deg\)\}", HTML)
    assert re.search(r"#v90\{left:0;top:31%;transform:rotate\(90deg\)\}", HTML)
    assert re.search(r"#v270\{right:0;top:31%;transform:rotate\(270deg\)\}", HTML)
    for view_id in ("v0", "v90", "v180", "v270"):
        assert f'id="{view_id}"' in HTML


def test_pure_black_background_everywhere():
    assert "background:#000" in HTML  # body + stage
    assert 'fill="#000000"' in HTML  # face disc: transparent in reflection
    assert "#101418" not in HTML  # old grey disc must not return


def test_offline_no_external_resources():
    assert not re.search(r"https?://|<link|@import|src=\"http", HTML)
    # The only fetch is the optional ?src= live-bridge hook; the embedded
    # payloads render without any network.
    assert HTML.count("fetch(") == 1
    assert 'get("src")' in HTML


def test_every_emotion_and_gesture_handled():
    for emotion in AvatarEmotion:
        assert re.search(rf"\b{emotion.value}:", HTML), emotion.value
    for gesture in AvatarGesture:
        assert f'"{gesture.value}"' in HTML, gesture.value  # whitelist
        assert f".g-{gesture.value} svg" in HTML, gesture.value  # styling


def test_arabic_tts_voice_selection_and_pause():
    assert "getVoices()" in HTML
    assert 'startsWith("ar")' in HTML  # any-Arabic fallback after ar-EG
    assert "onvoiceschanged" in HTML
    assert "pause_after_ms" in HTML
    assert "setTimeout" in HTML  # pause honoured between sequence items


def test_live_bridge_inputs_present():
    assert 'type="file"' in HTML  # load bridge JSON from disk (offline)
    assert "avatar-directive" in HTML  # postMessage hook
    assert "loadDirectives" in HTML
    # Untrusted payload text must go through textContent, never innerHTML.
    assert '$("text").textContent=p.text' in HTML
