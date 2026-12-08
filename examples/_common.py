"""Shared helpers for `dev_couple_peri_cfd` example sweep and plotting drivers."""

from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path
from typing import Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent


def run_binary(
    example: str,
    extra_args: Sequence[str] = (),
    *,
    features: str | None = None,
    cwd: Path = REPO_ROOT,
) -> str:
    """Build and run a `--release --example <example>` binary, returning stdout."""
    cmd = ["cargo", "run", "--release"]
    if features:
        cmd.extend(["--features", features])
    cmd.extend(["--example", example])
    if extra_args:
        cmd.append("--")
        cmd.extend(extra_args)
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True)
    return proc.stdout


def load_or_run_csv(
    from_csv: Path | None,
    example: str,
    csv_path: Path,
    extra_args: Sequence[str] = (),
) -> tuple[str, str, str]:
    """Read pre-captured CSV output or execute `run_binary` and persist `csv_path`.

    Returns `(raw_text, host, arch)`.
    """
    host = os.environ.get("MAC_RUN_HOST", platform.node())
    arch = platform.machine()
    if from_csv is not None:
        raw = from_csv.read_text()
        for line in raw.splitlines():
            if line.startswith("# host="):
                tokens = dict(
                    tok.split("=", 1) for tok in line[2:].split() if "=" in tok
                )
                host = tokens.get("host", host)
                arch = tokens.get("arch", arch)
                break
        return raw, host, arch

    raw = run_binary(example, extra_args=extra_args)
    csv_path.write_text(f"# host={host} arch={arch}\n" + raw)
    return raw, host, arch
