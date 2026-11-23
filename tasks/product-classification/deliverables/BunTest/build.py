"""Rebuild the one-off Bun quality test using the local sealed release and model."""

from importlib.metadata import version
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from framework.methodology.state import digest, write_json
from framework.release_management.releases import verify


RELEASE = "v0.4.49-position-balanced-rc.2"
MANIFEST_SHA256 = "685d8947e3f02c059f61c7483afcbdcf949606933cefbf2ec05b27ae3e58880e"
PACKAGE = "ezbase-agent-macos-arm64"
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "_virtualenv.pth", "_virtualenv.py")


def main():
    if (sys.platform, platform.machine(), sys.version_info[:2]) != ("darwin", "arm64", (3, 11)):
        raise SystemExit("Build with the project Python 3.11 environment on Apple Silicon macOS.")
    destination = HERE / PACKAGE
    if destination.exists():
        raise SystemExit(f"Package directory already exists: {destination}")
    bun = shutil.which("bun")
    if not bun:
        raise SystemExit("Bun is required to compile the launcher.")
    bundle = ROOT / ".artifacts/releases/product-classification" / RELEASE
    if digest(bundle / "manifest.json") != MANIFEST_SHA256:
        raise ValueError("Unexpected release manifest.")
    manifest = verify(bundle)
    model = manifest["models"][0]
    checkpoint = ROOT / model["download_path"]
    for name, checksum in model["files"].items():
        if digest(checkpoint / name) != checksum:
            raise ValueError(f"Unexpected checkpoint file: {name}")
    lock = bundle / "requirements.lock.txt"
    for line in lock.read_text().splitlines():
        name, expected = line.split("==")
        if version(name) != expected:
            raise ValueError(f"Installed {name} differs from the verified release requirement.")

    with TemporaryDirectory(dir=HERE, prefix=".staging-") as temporary:
        package = Path(temporary) / PACKAGE
        package.mkdir()
        shutil.copytree(bundle, package / "agenttrained", ignore=IGNORE)
        shutil.copytree(Path(sys.base_prefix), package / "python", symlinks=True, ignore=IGNORE)
        packages = package / "python/lib/python3.11/site-packages"
        shutil.copytree(Path(sysconfig.get_path("purelib")), packages, dirs_exist_ok=True, ignore=IGNORE)
        weights = package / "local-model"
        weights.mkdir()
        for name in model["files"]:
            shutil.copyfile(checkpoint / name, weights / name)
        for name in ("stream.py", "inference.sb", "README.md"):
            shutil.copyfile(HERE / name, package / name)
        subprocess.run(
            [bun, "build", "--compile", "--no-compile-autoload-dotenv",
             "--no-compile-autoload-bunfig", "--no-compile-autoload-tsconfig",
             "--no-compile-autoload-package-json", "--outfile", str(package / "ezbase-agent"),
             str(HERE / "agent.ts")],
            check=True, cwd=package,
        )
        for path in package.rglob("*"):
            if path.is_symlink() and (not path.resolve().is_relative_to(package) or not path.exists()):
                raise ValueError(f"Unexpected Python runtime link: {path.relative_to(package)}")
        write_json(package / "package.json", {
            "purpose": "One-off EZ-base quality evaluation",
            "platform": "macOS arm64",
            "release_id": RELEASE,
            "release_manifest_sha256": MANIFEST_SHA256,
            "model": model["id"],
            "python": platform.python_version(),
            "bun": subprocess.check_output([bun, "--version"], text=True).strip(),
            "dependencies_sha256": digest(lock),
            "output_format": "JSON Lines",
        })
        package.rename(destination)
    print(destination)


if __name__ == "__main__":
    main()
