#!/usr/bin/env python3
"""Run the MPI test programs that have no step of their own in ci.yml, on 1, 2 and 4 ranks.

A program that starts with `#![cfg(feature = "mpi-routing")]` is empty in the serial tests. So without a step
here or there nothing runs it. This script finds them itself: a new one needs no entry.

Run from the root of the repository. `--list` only names them.
"""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

GATE = re.compile(r'^#!\[cfg\(feature = "mpi-routing"\)\]', re.MULTILINE)
SECONDS = 300


def others():
    """Names of the programs that no step of ci.yml names."""
    steps = set(re.findall(r"--test (\w+)", Path(".github/workflows/ci.yml").read_text(encoding="utf-8")))
    files = sorted(Path("crates/peri_cfd/tests").glob("*.rs"))
    return [f.stem for f in files if f.stem not in steps and GATE.search(f.read_text(encoding="utf-8"))]


def main():
    names = others()
    if not names:
        print("Every MPI test program has its own step. Run this from the root of the repository.", file=sys.stderr)
        return 2
    if sys.argv[1:] == ["--list"]:
        print(*names, sep="\n")
        return 0
    build = ["cargo", "test", "--locked", "-p", "peri_cfd", "--features", "mpi-routing", "--no-run"]
    build += ["--message-format=json"] + [part for name in names for part in ("--test", name)]
    lines = subprocess.run(build, check=True, stdout=subprocess.PIPE, text=True).stdout.splitlines()
    built = [m for m in map(json.loads, lines) if m.get("executable") and "test" in m["target"]["kind"]]
    programs = {m["target"]["name"]: m["executable"] for m in built}
    wrong = []
    for name in names:
        for ranks in (1, 2, 4):
            start = time.monotonic()
            run = ["mpirun", "--oversubscribe", "-np", str(ranks), programs[name], "--nocapture"]
            try:
                done = subprocess.run(run, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=SECONDS)
                code, output = done.returncode, done.stdout
            except subprocess.TimeoutExpired as late:
                code, output = "timeout", late.stdout or b""
            print(f"{name}, {ranks} ranks: {code}, {time.monotonic() - start:.1f} s", flush=True)
            if code != 0:
                wrong.append(f"{name} on {ranks} ranks")
                print(output.decode(errors="replace"), flush=True)
    print(f"{len(names)} programs, {len(wrong)} runs failed", *wrong, sep="\n")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
