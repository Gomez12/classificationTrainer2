"""Exercise the offline Pi slash command in a pseudo-terminal."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import pty
import select
import signal
import struct
import subprocess
import sys
import tempfile
import termios
from time import monotonic

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK.parents[1]
BUNDLE = TASK / "deliverables/agenttrained"
EXTENSION = TASK / "deliverables/Cliscript/pi-extension.ts"


def run_case(pi, payload, expected, environment):
    terminal, child = pty.openpty()
    fcntl.ioctl(child, termios.TIOCSWINSZ, struct.pack("HHHH", 75, 132, 0, 0))
    command = [
        pi, "--offline", "--no-session", "--no-skills", "--no-prompt-templates", "--no-context-files",
        "--no-extensions", "--no-mcp", "--no-builtin-tools", "--no-approve",
        "--tui-mode", "regular", "-e", str(EXTENSION),
    ]
    process = subprocess.Popen(command, stdin=child, stdout=child, stderr=child, cwd=ROOT,
                               env=environment, start_new_session=True)
    os.close(child)
    capture = bytearray()

    def observe(timeout, markers):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            readable, _, _ = select.select([terminal], [], [], 0.25)
            if readable:
                try:
                    capture.extend(os.read(terminal, 65536))
                except OSError:
                    return False
            if all(marker in capture for marker in markers):
                return True
        return False

    try:
        if not observe(10, [b"pi-extension.ts"]):
            raise RuntimeError("The Pi extension did not load")
        os.write(terminal, ("/classify " + payload + "\r").encode())
        if not observe(75, [b"Classification result"]):
            raise RuntimeError("The Pi JSON viewer did not open")
        # Pi places the result editor at the end of its prefilled text.
        os.write(terminal, b"\x1b[5~\x1b[5~")
        markers = [b'"ClassificationVersion"', *[item.encode() for item in expected]]
        if not observe(10, markers):
            escaped = capture.decode(errors="replace")
            raise RuntimeError(f"The Pi JSON viewer did not render the expected fields: {escaped[-1800:]}")
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)
        os.close(terminal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pi", default="pi")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--expect-release")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="teacher-pi-") as scratch:
        folder = Path(scratch)
        sample = folder / "pi-fixture.json"
        sample.write_text(json.dumps({
            "ProductId": "PI-METAL-001", "description": "Koperen afvoer voor hemelwater van een dakgoot, afvoerbuis Ø80",
        }), encoding="utf-8")
        environment = {
            **os.environ, "PI_CODING_AGENT_DIR": str(folder / "pi"),
            "AGENTTRAINED_PYTHON": sys.executable, "AGENTTRAINED_MODEL_DIR": str(args.model_dir.resolve()),
            "HF_HOME": str(folder / "hf"), "TERM": "xterm-256color", "PYTORCH_ENABLE_MPS_FALLBACK": "1",
        }
        version = subprocess.check_output([args.pi, "--version"], text=True, env=environment).strip()
        markers = [f'"ReleaseVersion": {json.dumps(args.expect_release)}'] if args.expect_release else []
        run_case(args.pi, str(sample),
                 ['"PI-METAL-001"', '"Classification4Id": "55009"', '"Status": "classified"', *markers], environment)
        run_case(args.pi, '{"sku":"PI-INLINE-002"}',
                 ['"PI-INLINE-002"', '"Status": "needs_review"', '"insufficient_information"', *markers], environment)
    print(json.dumps({"pi_version": version, "file_classified": True, "inline_abstention": True,
                      "execution": "Offline Pi TUI in a local pseudo-terminal", "host_model_required": False,
                      **({"validated_release": args.expect_release} if args.expect_release else {})}))


if __name__ == "__main__":
    main()
