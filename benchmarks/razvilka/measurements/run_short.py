"""Compatibility entry point for the original four Short text measurements."""
import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = {
    "frida-18": "frida_18b",
    "frida-28": "frida_28b",
    "clef": "clef",
    "clef-flash": "clef_flash",
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=SCRIPTS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18084)
    args = parser.parse_args()
    script = Path(__file__).parent / SCRIPTS[args.arm] / "inference.py"
    sys.exit(subprocess.call([sys.executable, str(script), "--out", str(args.out), "--port", str(args.port)]))
