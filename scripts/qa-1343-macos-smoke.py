#!/usr/bin/env python3
"""MacOS arm64 first-launch smoke for a hosted GitHub Actions runner.

Run after bundling with:
  python3 smoke_po_app.py "$APP" desktop/dist/index.html \
    --evidence-dir "$RUNNER_TEMP/po1343-smoke"
Add --require-wizard when the runner has Accessibility permission. An unavailable
Accessibility probe does not turn a blank React screen into verified rendering.
"""

import argparse
import hashlib
import json
from html.parser import HTMLParser
import os
from pathlib import Path
import platform
import plistlib
import re
import socket
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit


WINDOW_PROBE = r"""
import ApplicationServices
import CoreGraphics
import Foundation

guard let pid = pid_t(CommandLine.arguments[1]) else { exit(2) }
let windows = CGWindowListCopyWindowInfo(
    [.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID
) as? [[String: Any]]
guard let windows else { print("gui-session-unavailable"); exit(0) }
let main = windows.contains { window in
    guard (window[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value == pid,
          (window[kCGWindowLayer as String] as? NSNumber)?.intValue == 0,
          let bounds = window[kCGWindowBounds as String] as? NSDictionary,
          let rect = CGRect(dictionaryRepresentation: bounds as CFDictionary)
    else { return false }
    return rect.width >= 850 && rect.height >= 560
}
guard main else { print("main-window-not-visible"); exit(0) }
guard AXIsProcessTrusted() else { print("main-window-visible; accessibility-unavailable"); exit(0) }

let app = AXUIElementCreateApplication(pid)
AXUIElementSetMessagingTimeout(app, 0.5)
var queue = [app]
var labels = [String]()
var webArea = false
func attribute(_ node: AXUIElement, _ key: String) -> CFTypeRef? {
    var value: CFTypeRef?
    return AXUIElementCopyAttributeValue(node, key as CFString, &value) == .success
        ? value : nil
}
var offset = 0
while offset < queue.count && offset < 600 {
    let node = queue[offset]
    offset += 1
    let role = attribute(node, kAXRoleAttribute) as? String
    webArea = webArea || role == "AXWebArea"
    for key in [kAXTitleAttribute, kAXDescriptionAttribute, kAXValueAttribute] {
        if let label = attribute(node, key) as? String { labels.append(label) }
    }
    if let children = attribute(node, kAXChildrenAttribute) as? [AXUIElement] {
        queue.append(contentsOf: children)
    }
}
let all = labels.joined(separator: " ").lowercased()
if webArea && all.contains("how to run the services")
        && all.contains("docker (recommended)") && all.contains("external servers") {
    print("main-window-visible; react-setup-wizard-verified")
} else {
    print("main-window-visible; wizard-text-not-observed")
}
"""


class FrontendAssets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        value = attrs.get("src" if tag == "script" else "href")
        if value and ((tag == "script") or (tag == "link" and attrs.get("rel") in {
            "stylesheet", "modulepreload",
        })):
            url = urlsplit(value)
            if not url.scheme and not url.netloc:
                self.paths.append(url.path.lstrip("/"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same_frontend(app, expected):
    dist = app / "Contents/Resources/dist"
    installed = dist / "index.html"
    if not installed.is_file() or digest(installed) != digest(expected):
        raise RuntimeError("Bundled frontend index differs from the expected build")
    parser = FrontendAssets()
    parser.feed(installed.read_text(encoding="utf-8"))
    if not any(path.endswith(".js") for path in parser.paths):
        raise RuntimeError("Bundled index does not reference an application JS entry")
    for asset in sorted(set(parser.paths)):
        bundled = dist / asset
        source = expected.parent / asset
        if not bundled.resolve().is_relative_to(dist.resolve()):
            raise RuntimeError("Frontend asset points outside the resource directory")
        if not bundled.is_file() or not source.is_file() or digest(bundled) != digest(source):
            raise RuntimeError(f"Frontend asset is absent or differs: {asset}")
    print(f"Frontend resources match the expected index and entry assets: {digest(installed)}")


def lsof(pid, *selector):
    result = subprocess.run(
        ["/usr/sbin/lsof", "-nP", "-a", "-p", str(pid), *selector, "-FpnT"],
        capture_output=True, text=True, timeout=6,
    )
    if result.stderr.strip():
        raise RuntimeError(f"lsof could not inspect PID {pid}: {result.stderr.strip()}")
    if result.returncode == 1 and not result.stdout.strip():
        return ""
    if result.returncode != 0 or f"p{pid}" not in result.stdout.splitlines():
        raise RuntimeError(f"lsof returned an inconclusive result for PID {pid}")
    return result.stdout


def tcp_listeners(pid):
    return lsof(pid, "-iTCP", "-sTCP:LISTEN")


def check_lsof():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as control:
        control.bind(("127.0.0.1", 0))
        control.listen(1)
        port = control.getsockname()[1]
        if f"127.0.0.1:{port}" not in tcp_listeners(os.getpid()):
            raise RuntimeError("lsof failed the same-user TCP listener positive control")
    if tcp_listeners(os.getpid()):
        raise RuntimeError("lsof failed the matching no-listener control")


def fresh_runner_profile():
    runner_home = Path.home()
    profile = runner_home / "Library/Application Support/project-orchestrator"
    if profile.exists() or profile.is_symlink():
        raise RuntimeError("The runner already has a Project Orchestrator profile")
    return runner_home, profile / "config.yaml"


def check_docker(runner_home):
    # Match the macOS socket discovery used by the application, including the
    # selected Docker context. Only connect for availability; send no commands.
    paths = {Path("/var/run/docker.sock"), Path("/var/run/docker.sock.raw")}
    paths.update(runner_home / p for p in (
        ".docker/run/docker.sock", ".docker/desktop/docker.sock",
        ".orbstack/run/docker.sock", ".colima/default/docker.sock",
        ".colima/docker.sock", ".rd/docker.sock", ".lima/docker/sock/docker.sock",
    ))
    if os.environ.get("XDG_RUNTIME_DIR"):
        paths.add(Path(os.environ["XDG_RUNTIME_DIR"]) / "docker.sock")
    hosts = [os.environ.get("DOCKER_HOST", "")]
    docker_config = runner_home / ".docker/config.json"
    if docker_config.is_file():
        current = json.loads(docker_config.read_text(encoding="utf-8")).get("currentContext")
        if current and current != "default":
            for path in (runner_home / ".docker/contexts/meta").glob("*/meta.json"):
                meta = json.loads(path.read_text(encoding="utf-8"))
                if meta.get("Name") == current:
                    hosts.append(meta.get("Endpoints", {}).get("docker", {}).get("Host", ""))
    paths.update(Path(host.removeprefix("unix://")) for host in hosts
                 if host.startswith("unix://"))
    for path in sorted(paths):
        if not path.exists():
            continue
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
            peer.settimeout(0.5)
            try:
                peer.connect(str(path))
            except (FileNotFoundError, ConnectionRefusedError, PermissionError):
                continue
            except TimeoutError:
                raise RuntimeError(f"Docker socket availability is inconclusive: {path}")
        raise RuntimeError(f"A usable Docker socket exists on the runner: {path}")


def observe_app(executable, work, evidence, require_wizard):
    runner_home, config = fresh_runner_profile()
    check_docker(runner_home)
    profile_tmp = work / "tmp"
    launch_dir = work / "launch"
    for directory in (profile_tmp, launch_dir):
        directory.mkdir(mode=0o700)
    log = evidence / "app.log"
    env = {key: os.environ[key] for key in ("HOME", "DOCKER_HOST", "XDG_RUNTIME_DIR")
           if key in os.environ}
    env.update({
        "TMPDIR": str(profile_tmp), "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "LANG": "en_US.UTF-8", "RUST_LOG": "info", "NO_COLOR": "1",
    })
    source = work / "probe.swift"
    source.write_text(WINDOW_PROBE, encoding="utf-8")
    probe = work / "probe"
    subprocess.run(
        ["/usr/bin/swiftc", "-module-cache-path", str(work / "swift-cache"),
         str(source), "-o", str(probe)], check=True, timeout=60,
    )
    check_lsof()
    with log.open("wb") as stream:
        app = subprocess.Popen([str(executable)], cwd=launch_dir, env=env,
                               stdin=subprocess.DEVNULL, stdout=stream,
                               stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 45
            last = "not-yet-observed"
            last_window_probe = 0.0
            complete_since = None
            observations = 0
            checked_pid = False
            with (evidence / "observations.txt").open("w", encoding="utf-8") as trace:
                while time.monotonic() < deadline:
                    if app.poll() is not None:
                        raise RuntimeError(f"App exited early with status {app.returncode}")
                    if not checked_pid:
                        executable_files = lsof(app.pid, "-d", "txt")
                        checked_pid = f"n{executable}" in executable_files.splitlines()
                        if not checked_pid and observations >= 3:
                            raise RuntimeError("Unable to tie lsof's inspected PID to the requested app")
                    if tcp_listeners(app.pid):
                        raise RuntimeError(f"TCP LISTEN observed on the app's PID {app.pid}")
                    observations += 1
                    log_text = log.read_text(encoding="utf-8", errors="replace")
                    if re.search(r"Engine error:|Failed to (load|generate default) config", log_text):
                        raise RuntimeError("The application reported a startup error")
                    if time.monotonic() - last_window_probe >= 1:
                        result = subprocess.run([str(probe), str(app.pid)], capture_output=True,
                                                text=True, timeout=7, check=True)
                        last = result.stdout.strip()
                        last_window_probe = time.monotonic()
                        if last == "gui-session-unavailable":
                            raise RuntimeError("The hosted job has no accessible GUI session")
                    trace.write(f"sample={observations} pid={app.pid} tcp_listeners=0 {last}\n")
                    trace.flush()
                    config_text = config.read_text(encoding="utf-8") if config.is_file() else ""
                    ready = checked_pid and bool(re.search(r"(?m)^setup_completed:\s*false\s*$", config_text))
                    ready = ready and "[splash] splash started" in log_text
                    ready = ready and bool(re.search(r"\[splash\] check_health .* -> ok \{", log_text))
                    ready = ready and "Splash screen signaled ready" in log_text
                    ready = ready and bool(re.search(
                        r"(?m)HTTP exposure applied[^\n]*enabled=false[^\n]*listening=false", log_text
                    ))
                    ready = ready and last.startswith("main-window-visible")
                    if ready:
                        if complete_since is None:
                            complete_since = time.monotonic()
                        if time.monotonic() - complete_since >= 3:
                            if not require_wizard or "react-setup-wizard-verified" in last:
                                break
                    else:
                        complete_since = None
                    time.sleep(0.35)
                else:
                    raise RuntimeError(f"First-launch evidence did not settle within the time limit; {last}")
            print(f"PASS: WebKit splash executed, IPC health replied, main window visible, "
                  f"and {observations} PID-owned TCP checks found no listening socket.")
            if "react-setup-wizard-verified" in last:
                print("PASS: Accessibility exposed the React setup wizard text.")
            else:
                print(f"UNVERIFIED: React setup wizard content ({last}).")
        finally:
            if app.poll() is None:
                app.terminate()
                try:
                    app.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    app.kill()
                    app.wait(timeout=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("expected_index", type=Path)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--require-wizard", action="store_true")
    args = parser.parse_args()
    required_env = {
        "GITHUB_ACTIONS": "true", "RUNNER_ENVIRONMENT": "github-hosted", "RUNNER_OS": "macOS",
    }
    if (platform.system() != "Darwin" or platform.machine() != "arm64"
            or any(os.environ.get(key) != value for key, value in required_env.items())):
        parser.error("Run the bundle only on the hosted macos-15 arm64 job")
    app = args.app.resolve(strict=True)
    with (app / "Contents/Info.plist").open("rb") as f:
        metadata = plistlib.load(f)
    if metadata.get("CFBundleIdentifier") != "holdings.ffs.project-orchestrator":
        raise RuntimeError("This is not the Project Orchestrator bundle")
    executable_name = metadata["CFBundleExecutable"]
    if Path(executable_name).name != executable_name:
        raise RuntimeError("Invalid CFBundleExecutable")
    executable = (app / "Contents/MacOS" / executable_name).resolve(strict=True)
    if not executable.is_relative_to((app / "Contents/MacOS").resolve()):
        raise RuntimeError("Executable points outside the bundle")
    same_frontend(app, args.expected_index.resolve(strict=True))
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="po-smoke.", dir="/private/tmp") as work:
        observe_app(executable, Path(work), args.evidence_dir.resolve(), args.require_wizard)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, subprocess.SubprocessError, KeyError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(1)
