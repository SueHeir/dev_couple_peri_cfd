#!/usr/bin/env python3
"""Every test of a program with several tests that use MPI must start with the MPI lock.

MPI is started for calls from one thread at a time, but the tests of a program run in parallel
threads. Without `mpi_test_guard()` some runs crash. One test without it is enough, so the rule
holds for all tests of such a program. A program with one test needs no lock until it gets a second.

Run from the root of the repository. `--self-test` checks the check.
"""

import re
import sys
from pathlib import Path

# What brings a communicator into a test program here. Add any new way.
MPI = re.compile(r"\b(?:CommPlugin|FieldDefaultPlugins|CommHandle::new)\b")
TEST = re.compile(r"#\[test\]")
# Further attributes, the head of the function, and its first statement.
LOCKED = re.compile(r"\s*(?:#\[[^\]]*\]\s*)*fn\s+\w+\s*\(\s*\)[^{;]*\{\s*let _\w+ = mpi_test_guard\(\);")
NAME = re.compile(r"\bfn\s+(\w+)")
MODULE = re.compile(r"^\s*(?:pub\s+)?mod\s+(\w+)\s*;", re.MULTILINE)


def without_comments(text):
    """The code without `//` comments, with the same lines."""
    return re.sub(r"//[^\n]*", "", text)


def unlocked(code, helpers=""):
    """Line and name of each test without the lock, and whether the program needs it."""
    tests = list(TEST.finditer(code))
    if len(tests) < 2 or not MPI.search(code + helpers):
        return [], False
    found = [
        (code.count("\n", 0, test.start()) + 1, NAME.search(code, test.end()).group(1))
        for test in tests
        if not LOCKED.match(code, test.end())
    ]
    return found, True


def helper_code(path, code):
    """The code of the modules in files of their own, such as `tests/common/mod.rs`."""
    files = [
        file
        for name in MODULE.findall(code)
        for file in (path.parent / name / "mod.rs", path.parent / f"{name}.rs")
        if file.is_file()
    ]
    return "\n".join(without_comments(file.read_text(encoding="utf-8")) for file in files)


def self_test():
    lock = "let _mpi = mpi_test_guard();"
    test = "#[test]\n#[should_panic(expected = \"x\")]\nfn {}() {{\n    // Why.\n    {}\n}}\n"
    app = "fn app() { App::new().add_plugins(CommPlugin); }\n"
    good, bad = test.format("good", lock), test.format("bad", "app();")
    late = test.format("late", f"app();\n    {lock}")
    for code, helpers, want in [
        (app + good + good, "", []),
        (app + good + bad, "", ["bad"]),
        (app + good + late, "", ["late"]),
        (app + bad, "", []),
        (bad + bad, "", []),
        ("// CommPlugin\n" + bad + bad, "", []),
        (bad + good, app, ["bad"]),
    ]:
        code = without_comments(code)
        names = [name for _, name in unlocked(code, helpers)[0]]
        assert names == want, f"{names} instead of {want} in\n{code}"


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return 0
    files = sorted(Path("crates").glob("*/tests/*.rs"))
    if not files:
        print("No test programs found. Run this from the root of the repository.", file=sys.stderr)
        return 2
    wrong, programs = [], 0
    for path in files:
        code = without_comments(path.read_text(encoding="utf-8"))
        found, needed = unlocked(code, helper_code(path, code))
        programs += needed
        wrong += [f"{path}:{line}: {name}" for line, name in found]
    if wrong:
        print(
            "These tests can use MPI at the same time as another test of their program. Start each "
            "with `let _mpi = mpi_test_guard();`, see crates/peri_cfd/tests/common/mod.rs:",
            *wrong,
            sep="\n",
            file=sys.stderr,
        )
        return 1
    print(f"{programs} test programs with several tests use MPI, all tests take the lock")
    return 0


if __name__ == "__main__":
    sys.exit(main())
