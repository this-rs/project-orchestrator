#!/usr/bin/python3
"""Exercise hot HTTP Settings on the packaged Linux desktop through AT-SPI.

Use a hosted Linux CI runner with a configured, disposable profile. Launch the
installed .deb binary and this script in the same Xvfb/D-Bus session. The
default path opens or creates a workspace and clicks Settings in Auth OFF.
Requires python3-gi, gir1.2-atspi-2.0, at-spi2-core and xdotool.
Pass --settings-open only if the legitimate runtime Settings page is already open.

Usage:
  /usr/bin/python3 check_http_settings.py PID /usr/bin/APP PORT --expected-sha FULL_SHA
The optional --account path proves the account menu separately.
Pass --chat-stdin FIXTURE_DIR/fake-stdin.jsonl to prove a first chat while
HTTP is off. --chat-at bind-conflict sends that turn while the port is blocked.

Defaults to testing IPv4 and IPv6 on one PID, including a real bind conflict.
The initial setup, packaged MCP tool scope and standalone server are separate.
"""

import argparse
from collections import deque
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time


EXPOSURE_SWITCH = "Open the HTTP server for other devices"
OFF_STATUS = "Off: no port is open."
TOGGLE_CHAT = "Toggle chat"
CHAT_PROMPT = "PO 1343 desktop smoke test"
CHAT_ANSWER = "PO-1343-FIXTURE-FIRST-TURN-OK"


def wait_for(description, probe, seconds=14):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        got = probe()
        if got is not None and got is not False:
            return got
        time.sleep(0.25)
    raise RuntimeError(f"Did not observe {description}")


def verify_process(pid, binary):
    process = Path(f"/proc/{pid}")
    if (process / "exe").resolve(strict=True) != binary:
        raise RuntimeError("PID does not refer to the installed desktop binary")
    return (process / "stat").read_text().rsplit(")", 1)[1].split()[19]


def owned_listeners(pid):
    inode_ids = set()
    for fd in Path(f"/proc/{pid}/fd").iterdir():
        try:
            target = os.readlink(fd)
        except FileNotFoundError:
            continue
        if target.startswith("socket:["):
            inode_ids.add(target[8:-1])
    return set().union(*(
        parse_listeners(Path(f"/proc/{pid}/net/{table}").read_text(), inode_ids)
        for table in ("tcp", "tcp6")
    ))


def parse_listeners(table, inode_ids):
    result = set()
    for row in table.splitlines()[1:]:
        parts = row.split()
        if parts[3] != "0A" or parts[9] not in inode_ids:
            continue
        raw_addr, raw_port = parts[1].split(":")
        packed = b"".join(int(raw_addr[i:i + 8], 16).to_bytes(4, sys.byteorder)
                          for i in range(0, len(raw_addr), 8))
        result.add((str(ipaddress.ip_address(packed)), int(raw_port, 16)))
    return result


def app_accessible(atspi, pid):
    desktop = atspi.get_desktop(0)
    if desktop is None:
        return None
    for index in range(desktop.get_child_count()):
        app = desktop.get_child_at_index(index)
        if app is not None and app.get_process_id() == pid:
            return app
    return None


def tree(root):
    pending = deque([root])
    for _ in range(1200):
        if not pending:
            break
        item = pending.popleft()
        if item is None:
            continue
        yield item
        pending.extend(item.get_child_at_index(i) for i in range(item.get_child_count()))


class Settings:
    def __init__(self, atspi, glib, pid):
        self.atspi, self.glib, self.pid = atspi, glib, pid

    def find(self, predicate, within=None):
        try:
            root = within() if within is not None else app_accessible(self.atspi, self.pid)
            if root is None:
                return None
            return next((node for node in tree(root) if predicate(node)), None)
        except self.glib.Error:
            # React can replace a widget between listing and querying its child.
            return None

    def has_state(self, node, state):
        return node.get_state_set().contains(state)

    def widget(self, label, *, action=False, prefix=False, role=None, within=None):
        def matches(node):
            name = (node.get_name() or node.get_description() or "").strip()
            if not (name.startswith(label) if prefix else name == label):
                return False
            if role is not None and node.get_role() != role:
                return False
            if action:
                return self.has_state(node, self.atspi.StateType.VISIBLE) and self.has_state(
                    node, self.atspi.StateType.SENSITIVE) and bool(node.get_action_iface())
            return True
        return self.find(matches, within)

    def press(self, label, *, prefix=False, role=None, pointer=False, within=None):
        try:
            node = wait_for(label, lambda: self.widget(label, action=True, prefix=prefix, role=role, within=within))
        except RuntimeError:
            self.report_visible_controls()
            raise
        component = node.get_component_iface()
        if component and not self.has_state(node, self.atspi.StateType.SHOWING):
            component.scroll_to(self.atspi.ScrollType.ANYWHERE)
        if pointer and component:
            point = component.get_extents(self.atspi.CoordType.SCREEN)
            if point.width > 0 and point.height > 0:
                subprocess.run(["xdotool", "mousemove", str(point.x + point.width // 2),
                                str(point.y + point.height // 2), "click", "1"], check=True, timeout=4)
                return
        actions = node.get_action_iface()
        if not actions.do_action(0):
            raise RuntimeError(f"Accessibility action refused for {label}")

    def has_text(self, expected, *, prefix=False):
        def matches(node):
            value = (node.get_name() or "").strip()
            if not value and node.get_role_name() in {"text", "static", "status bar", "paragraph"}:
                readable = node.get_text_iface()
                if readable:
                    value = (self.atspi.Text.get_text(readable, 0, -1) or "").strip()
            return value.startswith(expected) if prefix else expected == value
        return self.find(matches) is not None

    def open(self, account, settings_open):
        if settings_open:
            print("Navigation: manual, Settings was already open", flush=True)
        elif account:
            node = wait_for("account menu button", lambda: self.find(lambda obj: (
                (obj.get_name() or "").strip() in {account, f"Account menu for {account}"}
                and obj.get_role_name() in {"push button", "button"} and obj.get_action_iface()
            )))
            if not node.get_action_iface().do_action(0):
                raise RuntimeError("Could not open the account menu")
            self.press("Settings")
            print("Navigation: signed-in account menu", flush=True)
        else:
            self.press("Settings")
            print("Navigation: standalone Settings button", flush=True)
        for _ in range(35):
            if self.has_text("How to run the services") or self.has_text("Docker (recommended)"):
                raise RuntimeError("Settings opened the reconfiguration wizard, which has no live Save")
            if self.has_text("HTTP server") and self.widget(EXPOSURE_SWITCH, action=True, prefix=True):
                return
            time.sleep(0.25)
        raise RuntimeError("The runtime HTTP Settings controls were not reached")

    def toggle(self, enabled):
        if bool(self.address_field()) != enabled:
            self.press(EXPOSURE_SWITCH, prefix=True, pointer=True)
            wait_for("HTTP address field visibility", lambda: bool(self.address_field()) == enabled)

    def replace_text(self, node, text):
        component = node.get_component_iface()
        if not component:
            raise RuntimeError(f"Could not focus the field for {text}")
        point = component.get_extents(self.atspi.CoordType.SCREEN)
        if point.width <= 0 or point.height <= 0:
            raise RuntimeError("The target entry has no visible bounds")
        subprocess.run(["xdotool", "mousemove", str(point.x + point.width // 2),
                        str(point.y + point.height // 2), "click", "1"], check=True, timeout=4)
        # Actual X11 key events also go through React's controlled input handler.
        subprocess.run(["xdotool", "key", "--clearmodifiers", "ctrl+a"], check=True, timeout=4)
        subprocess.run(["xdotool", "type", "--clearmodifiers", "--", text],
                       check=True, timeout=4)
        readable = node.get_text_iface()
        if readable is not None:
            wait_for("the text typed into the app", lambda: self.atspi.Text.get_text(readable, 0, -1) == text)

    def field(self, label, *, multiline=False, placeholder=None, within=None):
        def matches(node):
            names = {(node.get_name() or "").strip(), (node.get_description() or "").strip()}
            attributes = node.get_attributes() or {}
            names.update({attributes.get("placeholder-text"), attributes.get("placeholder")})
            if multiline and self.has_state(node, self.atspi.StateType.MULTI_LINE):
                return True
            text_role = node.get_role_name() in {"entry", "text", "paragraph", "combo box"} or node.get_editable_text_iface()
            return bool(text_role and (label in names or (placeholder and placeholder in names)))
        return self.find(matches, within)

    def http_controls(self):
        return self.find(lambda node: node.get_role_name() == "landmark" and node.get_name() == "HTTP server")

    def save_http(self):
        self.press("Save", pointer=True, within=self.http_controls)

    def address_field(self):
        return self.field("Listening address", placeholder="127.0.0.1", within=self.http_controls)

    def set_address(self, address):
        try:
            field = wait_for("Listening address", self.address_field)
        except RuntimeError:
            self.report_visible_controls()
            raise
        self.replace_text(field, address)

    def status(self, expected, *, prefix=False):
        try:
            wait_for(expected, lambda: self.has_text(expected, prefix=prefix))
        except RuntimeError:
            self.report_visible_controls()
            raise

    def report_visible_controls(self):
        try:
            desktop = self.atspi.get_desktop(0)
            print(f"Accessibility registered {desktop.get_child_count()} applications", flush=True)
            for index in range(desktop.get_child_count()):
                app = desktop.get_child_at_index(index)
                if app is not None:
                    print(f"Accessible application PID {app.get_process_id()} ({app.get_name()})", flush=True)
            root = app_accessible(self.atspi, self.pid)
            if root is not None:
                for node in list(tree(root))[:120]:
                    label = (node.get_name() or "").strip()
                    if label and self.has_state(node, self.atspi.StateType.VISIBLE):
                        print(f"Accessible {node.get_role_name()}: {label[:100]}", flush=True)
        except self.glib.Error:
            print("Accessibility diagnostics lost the window while reading it", flush=True)

    def workspace(self):
        role = self.atspi.Role
        create = "Create a workspace"

        def selector():
            field = self.field("Workspace name")
            if field is not None:
                return ("create", field)
            if self.widget(create, action=True, role=role.PUSH_BUTTON):
                return ("show-form", None)
            return None

        def entry():
            if self.widget(TOGGLE_CHAT, action=True):
                return ("open", None)
            for label in (create, "Choose or create a workspace"):
                if self.widget(label, action=True, role=role.LINK):
                    return ("select", label)
            return selector()

        try:
            action, field = wait_for("workspace or first workspace form", entry, seconds=85)
            if action == "select":
                self.press(field, role=role.LINK, pointer=True)
                action, field = wait_for("workspace selector", selector)
            if action == "show-form":
                self.press(create, role=role.PUSH_BUTTON)
                field = wait_for("workspace name", lambda: self.field("Workspace name"))
                action = "create"
            if action == "create":
                self.replace_text(field, "PO 1343 Desktop QA")
                self.press("Create workspace")
            wait_for(TOGGLE_CHAT, lambda: self.widget(TOGGLE_CHAT, action=True))
        except RuntimeError:
            self.report_visible_controls()
            raise
        print("Workspace: ready through the app UI", flush=True)

    def first_chat(self, capture):
        if capture is not None and capture.exists() and capture.stat().st_size:
            raise RuntimeError("Expected an unused fake CLI stdin capture from the fresh fixture")
        self.press(TOGGLE_CHAT)
        routing = "Models for this conversation"
        chip = wait_for("chat model selection", lambda: self.widget(routing, action=True, prefix=True))
        if "Choose a provider" in chip.get_name():
            self.press(routing, prefix=True)
            self.press("Sonnet 5")
            self.press(routing, prefix=True)
        try:
            composer = wait_for("chat composer", lambda: self.field("Send a message...", multiline=True))
        except RuntimeError:
            self.report_visible_controls()
            raise
        self.replace_text(composer, CHAT_PROMPT)
        self.press("Send message")
        wait_for("fixture answer rendered by the chat", lambda: self.has_text(CHAT_ANSWER), seconds=55)
        if capture is not None:
            wait_for("fixture CLI received the typed prompt",
                     lambda: capture.is_file() and CHAT_PROMPT in capture.read_text(), seconds=10)
        self.press("Close")
        print("First chat: fixture answer rendered by the packaged app", flush=True)


def request_json(address, port, path):
    connection = http.client.HTTPConnection(address, port, timeout=3)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path} returned {response.status} on the bundled engine's listener")
        return json.loads(response.read(65536))
    finally:
        connection.close()


def check_http(address, port, expected_sha):
    if "status" not in request_json(address, port, "/health"):
        raise RuntimeError("The selected socket did not answer the bundled engine health")
    if expected_sha:
        build = request_json(address, port, "/api/version")["build"]
        if build["git_sha"] != expected_sha or build["profile"] != "release":
            raise RuntimeError(f"Unexpected engine revision or profile: {build}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("binary", type=Path)
    parser.add_argument("port", type=int)
    parser.add_argument("--account", help="Separate proof through the signed-in account menu")
    parser.add_argument("--address", action="append", choices=["::1", "127.0.0.1"],
                        help="Address to exercise; repeat to test each on the same PID")
    parser.add_argument("--expected-sha", help="Full backend build.git_sha to require during ON")
    parser.add_argument("--verify-chat", action="store_true", help="Send a first turn and verify its fixture answer")
    parser.add_argument("--chat-stdin", type=Path, help="Fresh fake CLI stdin capture in the fixture")
    parser.add_argument("--chat-at", choices=["startup", "bind-conflict"], default="startup")
    parser.add_argument("--settings-open", action="store_true")
    args = parser.parse_args()
    addresses = args.address or ["127.0.0.1", "::1"]
    verify_chat = args.verify_chat or args.chat_stdin is not None
    if args.expected_sha and not re.fullmatch("[0-9a-f]{40}", args.expected_sha):
        parser.error("--expected-sha requires a full lowercase backend commit SHA")
    if args.settings_open and verify_chat:
        parser.error("Chat verification requires an initial workspace or workspace creation page")
    if args.account and args.settings_open:
        parser.error("--account and --settings-open prove different entry points")
    if not (sys.platform == "linux" and os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted"
            and os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("DISPLAY")
            and os.environ.get("DBUS_SESSION_BUS_ADDRESS")):
        parser.error("Use only a hosted GitHub Linux runner under Xvfb and a private D-Bus session")
    if not 1024 <= args.port <= 65535:
        parser.error("Use the dedicated unprivileged app port of the CI profile")
    import gi
    gi.require_version("Atspi", "2.0")
    from gi.repository import Atspi, GLib

    binary = args.binary.resolve(strict=True)
    start_at = verify_process(args.pid, binary)
    Atspi.init()
    Atspi.set_timeout(1500, 3500)
    settings = Settings(Atspi, GLib, args.pid)

    def listeners(expected):
        def observed():
            if verify_process(args.pid, binary) != start_at:
                raise RuntimeError("The desktop PID was replaced")
            return owned_listeners(args.pid) == expected
        wait_for(f"app-owned LISTEN set {sorted(expected)}", observed)

    listeners(set())
    if verify_chat and args.chat_at == "startup":
        settings.workspace()
        settings.first_chat(args.chat_stdin)
        listeners(set())
    settings.open(args.account, args.settings_open)
    settings.status(OFF_STATUS)
    print(f"OFF: Settings visible, no TCP LISTEN for PID {args.pid}", flush=True)
    settings.toggle(True)
    settings.set_address("127.0.0.999")
    if settings.widget("Save", action=True, within=settings.http_controls):
        raise RuntimeError("Settings allowed the invalid address to be saved")
    listeners(set())
    print("Invalid address: Save unavailable and no TCP listener", flush=True)
    for address in addresses:
        settings.toggle(True)
        settings.set_address(address)
        settings.save_http()
        display = f"[{address}]" if ":" in address else address
        settings.status(f"Listening on {display}:{args.port}.")
        listeners({(address, args.port)})
        check_http(address, args.port, args.expected_sha)
        print(f"ON: real health answered on {display}:{args.port} with the same PID", flush=True)
        settings.toggle(False)
        settings.save_http()
        settings.status(OFF_STATUS)
        listeners(set())
        print("OFF again: same PID and no listener", flush=True)
    address = addresses[-1]
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as blocker:
        if family == socket.AF_INET6:
            blocker.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        # Match the exact address after recent health exchanges entered TIME_WAIT.
        blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        blocker.bind((address, args.port))
        blocker.listen(1)
        settings.toggle(True)
        settings.set_address(address)
        settings.save_http()
        settings.status("Could not listen:", prefix=True)
        listeners(set())
        print("Bind conflict: Settings showed the error with no app listener", flush=True)
        if verify_chat and args.chat_at == "bind-conflict":
            settings.press("Back")
            settings.workspace()
            settings.first_chat(args.chat_stdin)
            listeners(set())
            settings.open(args.account, args.settings_open)
        settings.toggle(False)
        settings.save_http()
        settings.status(OFF_STATUS)
        listeners(set())
        print("Bind conflict: Settings IPC recovered while the blocker stayed active", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, ImportError, subprocess.SubprocessError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(1)
