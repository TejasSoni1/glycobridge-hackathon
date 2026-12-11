#!/usr/bin/env python3
"""Bundle the Stage 1 Champion v3 into ONE self-extracting file for the HDN VM.

    python scripts/bundle_stage1_champion.py
    # -> scripts/hdn_stage1_champion.py

Upload that single file to the HDN Jupyter VM home directory and run:

    # Tonight (default): train CV + valid + combined CV + stage1_model.json
    # export; NEVER touches test/.
    python ~/hdn_stage1_champion.py --cohort-dir ~/outputs/cohort \
        --raw-data-dir ~/gcs/raw-data --preproc-dir ~/gcs/pre-processed \
        --output-dir ~/outputs/stage1_champion

    # Friday 8:45 AM submission: retrains on train+valid and writes
    # <output-dir>/test_predictions.csv for every encounter in test/.
    python ~/hdn_stage1_champion.py --score-test --cohort-dir ~/outputs/cohort \
        --raw-data-dir ~/gcs/raw-data --preproc-dir ~/gcs/pre-processed \
        --output-dir ~/outputs/stage1_champion

The launcher extracts ``stage1_v3/champion.py`` next to itself (``~/``), then
re-runs the champion pipeline as a subprocess with every CLI argument
forwarded.  Re-running is idempotent: files are overwritten each time.

Only the Python standard library is needed to *run* the launcher; the
champion itself needs numpy / pandas / scipy / scikit-learn / matplotlib
exactly like the HDN base environment provides.  ``xgboost`` / ``lightgbm`` /
``catboost`` are optional and auto-detected at runtime.

Zero-PHI: this file contains code only — no patient data, no identifiers.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

SCRIPTS_DIR = Path(__file__).resolve().parent

LAUNCHER_TEMPLATE = '''#!/usr/bin/env python3
"""Self-extracting Stage 1 Champion v3 for the HDN VM (single file).

Usage:
    python hdn_stage1_champion.py [champion CLI options...]
    python hdn_stage1_champion.py --score-test [champion CLI options...]

Extracts the bundled ``stage1_v3/champion.py`` next to this file, then runs
the champion pipeline with all forwarded CLI arguments.  Default mode NEVER
touches ``test/``; ``--score-test`` is the Friday 8:45 AM submission mode.

Zero-PHI: this file contains only code — no patient data, no identifiers.
Bundled: {n_files} files, {payload_kb:.0f} KB compressed, built {built_utc}.
"""

from __future__ import annotations

import base64
import gzip
import subprocess
import sys
from pathlib import Path

FILES = {files_literal}


def _extract(root: Path) -> Path:
    for rel, blob in FILES.items():
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(gzip.decompress(base64.b64decode(blob)))
        print(f"[extract] {{rel}} ({{dest.stat().st_size}} bytes)")
    return root / "stage1_v3" / "champion.py"


def main() -> int:
    root = Path(__file__).resolve().parent
    if not root.is_dir() or not (root / ".").is_dir():
        root = Path.cwd()
    args = [a for a in sys.argv[1:] if a != "--extract-only"]
    extract_only = "--extract-only" in sys.argv[1:]

    init = root / "stage1_v3" / "__init__.py"
    if not init.exists() and not any(r == "stage1_v3/__init__.py" for r in FILES):
        init.parent.mkdir(parents=True, exist_ok=True)
        init.write_text(
            '"\\"Stage 1 Champion v3 package (extracted).\\"\\"\\n'
        )

    runner = _extract(root)
    if not runner.exists():
        print("[fatal] extraction failed: stage1_v3/champion.py missing", file=sys.stderr)
        return 2
    if extract_only:
        print("[extract-only] done.")
        return 0

    print("[run] forwarding to stage1_v3/champion.py ...")
    proc = subprocess.run([sys.executable, str(runner)] + args)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _payload(path: Path) -> str:
    raw = path.read_bytes()
    return base64.b64encode(gzip.compress(raw, mtime=0)).decode("ascii")


def _payload_from_text(text: str) -> str:
    return base64.b64encode(gzip.compress(text.encode("utf-8"), mtime=0)).decode("ascii")


def build_bundle(stage1_dir: Path, output: Path) -> Dict[str, object]:
    files: Dict[str, str] = {}
    champion = stage1_dir / "champion.py"
    if not champion.exists():
        raise SystemExit(f"[fatal] champion module not found: {champion}")
    files["stage1_v3/champion.py"] = _payload(champion)
    init = stage1_dir / "__init__.py"
    if init.exists():
        files["stage1_v3/__init__.py"] = _payload(init)
    else:
        files["stage1_v3/__init__.py"] = _payload_from_text(
            '"""Stage 1 Champion v3 package (bundled)."""\n'
        )

    total_kb = sum(len(v) for v in files.values()) / 1024.0
    code = LAUNCHER_TEMPLATE.format(
        files_literal=repr(files),
        n_files=len(files),
        payload_kb=total_kb,
        built_utc=datetime.now(timezone.utc).isoformat(timespec="minutes"),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(code, encoding="utf-8")
    return {"output": output, "n_files": len(files), "kb": round(total_kb, 1)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage1-dir",
        default=str(SCRIPTS_DIR / "stage1_v3"),
        help="folder with the stage1_v3 champion.py module",
    )
    parser.add_argument(
        "--output",
        default=str(SCRIPTS_DIR / "hdn_stage1_champion.py"),
        help="self-extracting launcher to write",
    )
    args = parser.parse_args(argv)
    info = build_bundle(Path(args.stage1_dir).resolve(), Path(args.output).resolve())
    print(
        f"[bundle] wrote {info['output']} ({info['n_files']} files, {info['kb']} KB payload)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
