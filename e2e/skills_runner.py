#!/usr/bin/env python3
"""Exercise skill forms against a new native PO/Obrain instance per mode."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

from form_runner import ROOT, parse_args, run


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--with-import", action="store_true", help="also require native signed exports")
    args = parse_args(parser)
    if os.environ.get("PO_TEST_SKILLS") != "1":
        parser.error("set PO_TEST_SKILLS=1 to run this isolated test")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    runs = []
    for mode in ("term", "kill"):
        with tempfile.TemporaryDirectory(prefix="po-skills-") as directory:
            runs.append(run(Path(directory).resolve(), mode, core_only=True, assets=args,
                            skills_only=True, with_import=args.with_import))
    print(json.dumps(dict(
        backend="obrain", runs=runs, skipped=[], run_id=os.environ.get("GITHUB_RUN_ID"),
        po_sha=subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip(),
        react_sha=subprocess.check_output(
            ["git", "-C", args.react, "rev-parse", "HEAD"], text=True).strip(),
    ), indent=2))
