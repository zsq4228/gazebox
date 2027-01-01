"""Smoke tests for permissions, macos, hotkey_quartz, menubar and the overlay on a real Mac.

Skipped everywhere else (see mac_gui.py). An "unknown" answer or a False here
means a system call is spelled wrong or missing, which nothing on Linux can show.
"""

import json
import subprocess
import time

from mac_gui import requires_mac_gui, run_scenario, smoke_out

from gazebox import macos, permissions

pytestmark = requires_mac_gui


def explain(result) -> str:
    return json.dumps(result, indent=1, default=str)


# ---- permissions ---------------------------------------------------------


def test_every_permission_probe_gives_a_real_answer():
    summary = permissions.summary()
    (smoke_out() / "permissions.json").write_text(explain(summary))
    for name in permissions.PANES:
        # "unknown" would mean the framework or symbol behind the probe is missing.
        assert summary[name] in ("granted", "denied", "not_asked"), explain(summary)
    assert isinstance(summary["secure_input"], bool), explain(summary)
    assert summary["platform"] == "darwin" and summary["macos"], explain(summary)


def test_the_preferred_call_forms_work_without_their_fallbacks():
    """Each probe has a fallback, which would hide a first choice that does not work."""
    assert permissions._hid_listen_access() in (0, 1, 2)
    assert permissions._ax_trusted_no_prompt() in (True, False)
    assert permissions._cg_listen_access() in (True, False)
    assert permissions._camera_status() in (0, 1, 2, 3)


def test_host_app_finds_the_responsible_process():
    host = permissions.host_app()
    assert set(host) == {"name", "bundle_id", "pid"}
    assert isinstance(host["pid"], int) and host["pid"] > 0, host


def test_an_app_is_named_from_its_process_id():
    """On a runner the responsible process is no app, so host_app() above comes back without a name whether
    the lookup works or not, and it swallows whatever the lookup raises. Finder is an app on every Mac."""
    found = subprocess.run(["pgrep", "-x", "Finder"], capture_output=True, text=True)
    assert found.stdout.split(), f"Finder is not running here: {found}"
    assert permissions._running_app(int(found.stdout.split()[0])) == ("Finder", "com.apple.finder")


def test_settings_pages_open():
    """Opens each privacy page; the screenshots show whether it was the right one."""
    opened = {}
    try:
        for name in permissions.PANES:
            opened[name] = permissions.open_settings(name)
            time.sleep(2.5)
            subprocess.run(["screencapture", "-x", str(smoke_out() / f"settings_{name}.png")], capture_output=True)
    finally:
        subprocess.run(["osascript", "-e", 'tell application "System Settings" to quit'], capture_output=True)
    assert opened == dict.fromkeys(permissions.PANES, True)


# ---- macos helpers -------------------------------------------------------


def test_app_running():
    assert macos.app_running("com.apple.finder") is True
    assert macos.app_running("com.example.gazebox.no-such-app") is False
    assert macos.skydive_running() in (True, False)


def test_warp_pointer_moves_the_pointer():
    import Quartz

    def position():
        location = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        return location.x, location.y

    before = position()
    try:
        assert macos.warp_pointer(321, 234) is True
        time.sleep(0.2)
        x, y = position()
        assert abs(x - 321) <= 1 and abs(y - 234) <= 1, (x, y)
    finally:
        macos.warp_pointer(*before)


# ---- GUI scenarios -------------------------------------------------------


def test_quartz_listener_hears_right_option_and_not_left():
    result = run_scenario("listener")
    assert result["started"] is True, explain(result)
    assert result["listener_error"] is None, explain(result)
    assert all(posted == "posted" for posted in result["post"].values()), explain(result)
    phases = result["phases"]
    assert phases["right_option"] == ["down", "up"], explain(result)
    assert phases["left_option"] == [], explain(result)
    assert phases["esc"] == ["esc"], explain(result)
    assert phases["both_options"] == ["down", "up"], explain(result)
    assert phases["side_bit"] == ["down", "up"], explain(result)
    assert phases["after_stop"] == [], explain(result)
    # stop() must take the tap down. False and nothing else: a check that could not be made is not a tap that is gone.
    assert result["tap_valid_after_stop"] is False, explain(result)
    # Times on the queue are time.monotonic() readings taken as the events arrived.
    assert result["lag_s"] and all(0 <= lag < 5 for lag in result["lag_s"]), explain(result)


def test_menu_bar_item_is_visible():
    result = run_scenario("menubar")
    assert result["menubar_error"] is None, explain(result)
    assert result["tray_created"] is True, explain(result)
    assert result["shown"]["visible"] is True, explain(result)
    assert result["shown"]["geometry"][2] > 0 and result["shown"]["geometry"][3] > 0, explain(result)
    # Hiding the Dock icon must leave the menu bar item in place.
    assert result["hide_dock_icon"] is True, explain(result)
    assert result["policy_after"] == 1, explain(result)  # NSApplicationActivationPolicyAccessory
    assert result["as_accessory"]["visible"] is True, explain(result)
    assert result["actions"] == {
        "calls": ["toggle_pause", ["set_skydive", True]],
        "pause_text": "Resume tracking",
    }, explain(result)
    assert result["visible_after_close"] is False, explain(result)


def test_overlay_marker_shows_in_a_screen_grab():
    result = run_scenario("overlay")
    assert "failed" not in result["grab"], explain(result)
    # The frame around a 400 x 240 rect is several thousand marker-coloured pixels.
    assert result["grab"]["marker_pixels"] >= 500, explain(result)
    windows = result["windows"]
    assert isinstance(windows, list) and windows, explain(result)
    assert all(w["ignores_mouse"] for w in windows if w["visible"]), explain(result)
