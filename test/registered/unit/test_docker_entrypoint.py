# SPDX-License-Identifier: Apache-2.0
"""Unit tests for docker/entrypoint.sh dispatch rules."""

import json
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

REPO_ROOT = Path(__file__).resolve().parents[3]
ENTRYPOINT = REPO_ROOT / "docker" / "entrypoint.sh"
DOCKERFILE = REPO_ROOT / "docker" / "Dockerfile"

_STUB_SCRIPT = """#!/usr/bin/env bash
printf '%s\\0' "$0" "$@" | {python} -c '
import json, sys
parts = sys.stdin.buffer.read().split(b"\\0")[:-1]
print(json.dumps([p.decode() for p in parts]))
'
"""


class TestDockerEntrypoint(CustomTestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.root = Path(self._tmpdir.name)
        self.bin_dir = self.root / "bin"
        self.bin_dir.mkdir()
        self._real_python = self._find_python()
        for name in ("python3", "python", "pytest", "sglang"):
            self._write_stub(self.bin_dir / name)

    @staticmethod
    def _find_python() -> str:
        import sys

        return sys.executable

    def _write_stub(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_STUB_SCRIPT.format(python=self._real_python))
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        return path

    def _run(self, *args: str, cwd: Path | None = None) -> tuple[list[str], str]:
        env = {
            **os.environ,
            "PATH": f"{self.bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        }
        proc = subprocess.run(
            [str(ENTRYPOINT), *args],
            capture_output=True,
            text=True,
            env=env,
            cwd=str(cwd or self.root),
            check=True,
        )
        return json.loads(proc.stdout), proc.stderr

    def test_server_flags_launch_server_preserving_argv(self):
        argv, stderr = self._run(
            "--model-path",
            "Qwen/Qwen3-8B",
            "--port",
            "30000",
            "--served-model-name",
            "My Model",
        )
        self.assertEqual(
            argv[1:],
            [
                "-m",
                "sglang.launch_server",
                "--model-path",
                "Qwen/Qwen3-8B",
                "--port",
                "30000",
                "--served-model-name",
                "My Model",
            ],
        )
        self.assertEqual(Path(argv[0]).name, "python3")
        self.assertEqual(stderr, "")

    def test_positional_model_path_maps_to_model_path_flag(self):
        """HF repo IDs, local model directories (which have execute bit set on
        directories), and bare local names must map to --model-path."""
        local_dir = self.root / "models" / "Qwen3-8B"
        local_dir.mkdir(parents=True)
        bare_dir = self.root / "my-local-model"
        bare_dir.mkdir()

        for model_arg in ("Qwen/Qwen3-8B", str(local_dir), "my-local-model"):
            with self.subTest(model_arg=model_arg):
                argv, stderr = self._run(model_arg, "--tp-size", "2")
                self.assertEqual(Path(argv[0]).name, "python3")
                self.assertEqual(
                    argv[1:],
                    [
                        "-m",
                        "sglang.launch_server",
                        "--model-path",
                        model_arg,
                        "--tp-size",
                        "2",
                    ],
                )
                self.assertEqual(stderr, "")

    def test_legacy_explicit_launch_server_works_with_deprecation_notice(self):
        custom_py = self._write_stub(self.root / "custom-bin" / "python3")
        for py_cmd in ("python3", "python", str(custom_py)):
            with self.subTest(py_cmd=py_cmd):
                argv, stderr = self._run(
                    py_cmd,
                    "-m",
                    "sglang.launch_server",
                    "--model-path",
                    "Qwen/Qwen3-8B",
                    "--port",
                    "30000",
                )
                self.assertEqual(
                    argv[1:],
                    [
                        "-m",
                        "sglang.launch_server",
                        "--model-path",
                        "Qwen/Qwen3-8B",
                        "--port",
                        "30000",
                    ],
                )
                self.assertIn("deprecated", stderr.lower())

    def test_shells_and_executables_pass_through_without_deprecation(self):
        custom_script = self._write_stub(self.root / "custom_tool.sh")

        for cmd in (
            ("pytest", "test/unit.py", "-v"),
            ("sglang", "serve", "--model-path", "Qwen/Qwen3-8B"),
            ("python3", "train.py", "--epochs", "1"),
            (str(custom_script), "--flag", "value"),
        ):
            with self.subTest(cmd=cmd):
                argv, stderr = self._run(*cmd)
                self.assertEqual(Path(argv[0]).name, Path(cmd[0]).name)
                self.assertEqual(argv[1:], list(cmd[1:]))
                self.assertEqual(stderr, "")

        # Real shell pass-through (matches Dockerfile default CMD ["/bin/bash"]).
        proc = subprocess.run(
            [str(ENTRYPOINT), "/bin/bash", "-c", "printf ok"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout, "ok")
        self.assertEqual(proc.stderr, "")

    def test_entrypoint_is_executable_and_wired_in_dockerfile(self):
        self.assertTrue(os.access(ENTRYPOINT, os.X_OK))
        dockerfile_text = DOCKERFILE.read_text()
        self.assertEqual(
            dockerfile_text.count('ENTRYPOINT ["/usr/local/bin/sglang-entrypoint.sh"]'),
            2,
        )
        self.assertEqual(
            dockerfile_text.count(
                "COPY --chown=root:root --chmod=755 docker/entrypoint.sh "
                "/usr/local/bin/sglang-entrypoint.sh"
            ),
            2,
        )


if __name__ == "__main__":
    unittest.main()
