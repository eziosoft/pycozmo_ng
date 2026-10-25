"""Browser-JS integrity checks for the web viewer.

Runs ``pycozmo_ng/tests/js/viewer_js_checks.mjs`` through Node: a static
referential-integrity scan of the inline module script and every static
JS module (every called identifier must exist), plus an actions.js smoke
test against a stub WebSocket. Skipped cleanly when Node is absent.

This is the check that would have caught the ``connectWS is not defined``
break from the actions extraction: ``node --check`` verifies syntax only,
so a call to a function that no longer exists reaches live testing
unnoticed (found in live testing on 2026-10-25).
"""

import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent / "js" / "viewer_js_checks.mjs"

requires_node = pytest.mark.skipif(
    shutil.which("node") is None, reason="node not available"
)


@requires_node
class TestViewerJsChecks:
    def run_checks(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["node", str(SCRIPT), *args],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def test_checks_pass_on_current_static_files(self):
        proc = self.run_checks()
        assert proc.returncode == 0, f"viewer JS checks failed:\n{proc.stdout}\n{proc.stderr}"

    def test_checks_catch_undefined_reference(self, tmp_path):
        """A call to a non-existent function must fail the local check."""
        broken = tmp_path / "index.html"
        broken.write_text(
            "<!DOCTYPE html><html><body><script type=\"module\">\n"
            "import * as THREE from 'three';\n"
            "const scene = new THREE.Scene();\n"
            "scene.add(new THREE.GridHelper(2000, 20));\n"
            "missingFunction();\n"
            "</script></body></html>",
            encoding="utf-8",
        )
        proc = self.run_checks(str(broken))
        assert proc.returncode != 0
        assert "missingFunction" in proc.stdout
