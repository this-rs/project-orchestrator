#!/usr/bin/python3
"""Exercise packaged PO OIDC through a real Chrome window on hosted Linux.

Use prepare before starting PO, then verify after launch in the same Xvfb and
D-Bus session. The fixture launcher continues to use its existing XDG paths.
The proof uses the installed package's OS handler. An absent URL field code is
an explicit failure and this script never replaces the PO desktop entry.
"""
import argparse
import configparser
import importlib.util
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


SCHEME = "holdings.ffs.project-orchestrator"
HANDLER = f"x-scheme-handler/{SCHEME}"
BROWSER_ENTRY = "po1343-qa-browser.desktop"
BROWSER_TYPES = ("x-scheme-handler/http", "x-scheme-handler/https")


def fixture_root(root):
    path = root.resolve(strict=True)
    if path.parent != Path("/tmp") or not path.name.startswith("po1343-fixture-"):
        raise RuntimeError("Use a fresh fixture.py directory under /tmp")
    if not (path / "state.json").is_file():
        raise RuntimeError("Fixture state file is missing")
    return path


def desktop_handler(desktop, binary):
    document = configparser.ConfigParser(interpolation=None)
    with desktop.open(encoding="utf-8") as contents:
        document.read_file(contents)
    entry = document["Desktop Entry"]
    command = shlex.split(entry.get("Exec", ""))
    if HANDLER not in entry.get("MimeType", "").split(";"):
        raise RuntimeError(f"{desktop.name} does not declare {HANDLER}")
    if not command or Path(command[0]).name != binary.name:
        raise RuntimeError(f"{desktop.name} does not execute the packaged desktop binary")
    if not {"%u", "%U"}.intersection(command[1:]):
        raise RuntimeError(f"{desktop.name} declares the scheme but Exec has no URL argument (%u or %U)")
    if entry.getboolean("DBusActivatable", fallback=False):
        raise RuntimeError("Expected the packaged Exec-based scheme handler")
    return desktop.name


def prepare(args, root):
    desktop = args.desktop_entry.resolve(strict=True)
    if desktop.parent != Path("/usr/share/applications"):
        raise RuntimeError("The acceptance test requires the package's installed OS desktop entry")
    desktop_id = desktop_handler(desktop, args.binary.resolve(strict=True))
    chrome = args.chrome
    if not chrome.is_absolute() or not chrome.is_file():
        raise RuntimeError("Chrome must be installed on the isolated runner")
    profile = root / "oidc-chrome"
    if profile.exists():
        raise RuntimeError("Use an unused browser profile")
    profile.mkdir(mode=0o700)
    applications = root / "data" / "applications"
    applications.mkdir(parents=True, exist_ok=True)
    if (applications / desktop_id).exists():
        raise RuntimeError("The private XDG profile shadows the package's desktop entry")
    (applications / BROWSER_ENTRY).write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Chrome PO OIDC QA\n"
        f"Exec={chrome} --user-data-dir={profile} --lang=en-US --no-first-run "
        "--no-default-browser-check --disable-background-networking "
        "--force-renderer-accessibility %u\n"
        f"MimeType={';'.join(BROWSER_TYPES)};\n",
        encoding="utf-8",
    )
    env = dict(os.environ, XDG_CONFIG_HOME=str(root / "config"), XDG_DATA_HOME=str(root / "data"))
    for entry, mime_types in ((desktop_id, (HANDLER,)), (BROWSER_ENTRY, BROWSER_TYPES)):
        subprocess.run(["xdg-mime", "default", entry, *mime_types], env=env, check=True, timeout=8)
        for mime in mime_types:
            chosen = subprocess.check_output(["xdg-mime", "query", "default", mime],
                                             env=env, text=True, timeout=8).strip()
            if chosen != entry:
                raise RuntimeError(f"XDG did not select the expected handler for {mime}")
    print(f"XDG handlers verified for packaged {desktop_id} and the isolated Chrome profile", flush=True)


def load_driver(path):
    spec = importlib.util.spec_from_file_location("po1343_ui_driver", path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    return driver


def chrome_accessible_pid(atspi, profile):
    desktop = atspi.get_desktop(0)
    marker = os.fsencode(f"--user-data-dir={profile}")
    candidates = []
    for index in range(desktop.get_child_count()):
        app = desktop.get_child_at_index(index)
        if app is None:
            continue
        pid = app.get_process_id()
        process = Path(f"/proc/{pid}")
        try:
            if (process / "exe").resolve(strict=True).name != "chrome":
                continue
            if marker in (process / "cmdline").read_bytes().split(b"\0"):
                return pid
            if app.get_name() == "Google Chrome":
                candidates.append(pid)
        except (FileNotFoundError, PermissionError):
            continue
    return candidates[0] if len(candidates) == 1 else None


def chrome_processes(profile):
    marker = os.fsencode(f"--user-data-dir={profile}")
    found = []
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():
            continue
        try:
            if ((process / "exe").resolve(strict=True).name == "chrome"
                    and marker in (process / "cmdline").read_bytes().split(b"\0")):
                found.append(int(process.name))
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return found


def verify(args, root):
    import gi
    gi.require_version("Atspi", "2.0")
    from gi.repository import Atspi, Gio, GLib

    driver = load_driver(args.ui_driver)
    binary = args.binary.resolve(strict=True)
    initial_start = driver.verify_process(args.pid, binary)
    Atspi.init()
    Atspi.set_timeout(1500, 3500)
    app = driver.Settings(Atspi, GLib, args.pid)
    session_bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)

    def check_owner():
        (owner,) = session_bus.call_sync(
            "org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus",
            "GetConnectionUnixProcessID", GLib.Variant("(s)", (f"{SCHEME}.SingleInstance",)),
            GLib.VariantType.new("(u)"), Gio.DBusCallFlags.NONE, 2500, None,
        ).unpack()
        if owner != args.pid:
            raise RuntimeError("The original desktop PID does not own the D-Bus single-instance service")

    def check_off():
        if driver.verify_process(args.pid, binary) != initial_start:
            raise RuntimeError("The original desktop process was replaced")
        if driver.owned_listeners(args.pid):
            raise RuntimeError("The desktop process acquired a TCP listener during OIDC")

    def sample(probe):
        check_off()
        return probe()

    check_off()
    signin = f"Sign in with {args.provider}"
    driver.wait_for(signin, lambda: sample(lambda: app.widget(signin, action=True)), seconds=65)
    check_owner()
    if chrome_accessible_pid(Atspi, root / "oidc-chrome") is not None:
        raise RuntimeError("The isolated display already contains a browser")
    app.press(signin, pointer=True)
    try:
        chrome_pid = driver.wait_for("the isolated system browser",
                                     lambda: sample(lambda: chrome_accessible_pid(Atspi, root / "oidc-chrome")),
                                     seconds=35)
    except RuntimeError:
        app.report_visible_controls()
        print(f"Chrome processes using this profile: {chrome_processes(root / 'oidc-chrome')}", flush=True)
        raise
    if chrome_pid == args.pid:
        raise RuntimeError("Expected a separate Chrome process")
    browser_env = dict(entry.split(b"=", 1) for entry in Path(f"/proc/{chrome_pid}/environ").read_bytes().split(b"\0") if b"=" in entry)
    for key in ("DBUS_SESSION_BUS_ADDRESS", "XDG_CONFIG_HOME", "XDG_DATA_HOME"):
        print(f"Chrome uses the test environment for {key}: "
              f"{browser_env.get(os.fsencode(key)) == os.fsencode(os.environ.get(key, ''))}", flush=True)
    print(f"Chrome: observed system browser PID {chrome_pid}", flush=True)
    browser = driver.Settings(Atspi, GLib, chrome_pid)
    if args.continue_label:
        driver.wait_for("provider continue action",
                        lambda: sample(lambda: browser.widget(args.continue_label, action=True)),
                        seconds=35)
        browser.press(args.continue_label, pointer=True)

    def account_menu():
        for label in (f"Account menu for {args.account}", args.account):
            if app.widget(label, action=True):
                return label
        node = app.find(lambda candidate: (
            candidate.get_role_name() in {"button", "push button", "combo box"}
            and (candidate.get_name() or "").strip().endswith(f" {args.account}")
            and app.has_state(candidate, Atspi.StateType.VISIBLE)
            and candidate.get_action_iface()
        ))
        return node.get_name().strip() if node is not None else None

    def account_result():
        if app.has_text("Authentication failed"):
            raise RuntimeError("PO displayed Authentication failed after the browser interaction")
        return account_menu()

    def account_or_prompt():
        label = account_result()
        if label:
            return ("account", label)
        for label in ("Open Project Orchestrator", "Open xdg-open"):
            if browser.widget(label, action=True):
                return ("prompt", label)
        return None

    action, label = driver.wait_for("Chrome protocol confirmation or signed-in account",
                                    lambda: sample(account_or_prompt), seconds=45)
    if action == "prompt":
        time.sleep(1)
        browser.press(label, pointer=True)
        try:
            driver.wait_for("Chrome to dismiss the protocol prompt",
                            lambda: browser.widget(label, action=True) is None, seconds=4)
        except RuntimeError:
            browser.press(label)
            driver.wait_for("Chrome to dismiss the protocol prompt",
                            lambda: browser.widget(label, action=True) is None, seconds=6)
        print("Chrome: accepted the external-application prompt", flush=True)
        try:
            label = driver.wait_for("the authenticated account in the original PO window",
                                    lambda: sample(account_result), seconds=45)
        except RuntimeError:
            app.report_visible_controls()
            raise
    app.press(label, pointer=True)
    driver.wait_for("the fixture e-mail in the account menu",
                    lambda: sample(lambda: app.has_text(args.email)), seconds=15)
    check_owner()
    check_off()
    print(f"OIDC: same desktop PID {args.pid} and D-Bus owner; fixture identity visible; zero app TCP listeners",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("binary", type=Path)
    modes = parser.add_subparsers(dest="mode", required=True)
    setup = modes.add_parser("prepare")
    setup.add_argument("--desktop-entry", type=Path,
                       default=Path("/usr/share/applications/Project Orchestrator.desktop"))
    setup.add_argument("--chrome", type=Path, default=Path("/usr/bin/google-chrome"))
    test = modes.add_parser("verify")
    test.add_argument("pid", type=int)
    test.add_argument("ui_driver", type=Path)
    test.add_argument("--provider", required=True)
    test.add_argument("--account", required=True)
    test.add_argument("--email", required=True)
    test.add_argument("--continue-label")
    args = parser.parse_args()
    if not (sys.platform == "linux" and os.environ.get("GITHUB_ACTIONS") == "true"
            and os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted"
            and os.environ.get("PO1343_DISPOSABLE_LINUX") == "1"
            and os.environ.get("DISPLAY") and os.environ.get("DBUS_SESSION_BUS_ADDRESS")):
        parser.error("Run only on hosted GitHub Linux in the isolated Xvfb/D-Bus session")
    root = fixture_root(args.fixture)
    if args.mode == "prepare":
        prepare(args, root)
    else:
        verify(args, root)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, KeyError, configparser.Error,
            subprocess.SubprocessError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(1)
