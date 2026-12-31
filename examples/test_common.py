#!/usr/bin/env python3
"""Tests for the host label in `examples/_common.py`.

    python3 examples/test_common.py
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common


class TestHostLabel(unittest.TestCase):
    def label(self, given, system="Linux", machine="x86_64"):
        env = {"MAC_RUN_HOST": given, "HOSTNAME": "private-name"}
        with mock.patch.dict(os.environ, env), \
                mock.patch("platform.node", return_value="private-name"), \
                mock.patch("platform.system", return_value=system), \
                mock.patch("platform.machine", return_value=machine):
            return _common.host_label()

    def test_a_given_label_wins(self):
        self.assertEqual(self.label("node-a"), "node-a")

    def test_the_default_is_the_platform_not_the_machine_name(self):
        self.assertEqual(self.label(""), "linux-x86_64")
        self.assertEqual(self.label("", "Darwin", "arm64"), "macos-arm64")

    def test_the_shell_scripts_use_the_same_rule(self):
        root = Path(__file__).resolve().parent
        env = {k: v for k, v in os.environ.items() if k != "MAC_RUN_HOST"}
        with mock.patch.dict(os.environ, env, clear=True):
            want = _common.host_label()
        seen = 0
        for script in sorted(root.glob("*/*.sh")):
            text = script.read_text()
            self.assertNotIn("hostname", text, script)
            start = text.find("${MAC_RUN_HOST:-")
            if start < 0:
                continue
            word = text[start:text.index(")}", start) + 2]
            got = subprocess.run(["bash", "-c", f'echo "{word}"'], env=env,
                                 capture_output=True, text=True, check=True)
            self.assertEqual(got.stdout.strip(), want, script)
            seen += 1
        self.assertGreater(seen, 0)


if __name__ == "__main__":
    unittest.main()
