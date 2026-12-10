#!/usr/bin/env python3
"""Bundle the Stage 1 arena into ONE self-extracting file for the HDN VM.

    python scripts/bundle_stage1_for_hdn.py
    # -> scripts/hdn_stage1_arena.py

Upload that single file to the HDN Jupyter VM home directory and run:

    python ~/hdn_stage1_arena.py --cohort-dir ~/outputs/cohort \
        --raw-data-dir ~/gcs/raw-data --output-dir ~/outputs/stage1_arena

The launcher extracts ``stage1/*.py`` and ``run_stage1_benchmark.py`` next to
itself (``~/``), then re-runs the benchmark as a subprocess with every CLI
argument forwarded.  Re-running is idempotent: files are overwritten each time.

Only the Python standard library is needed to *run* the launcher; the
benchmark itself needs numpy/pandas/scikit-learn/matplotlib exactly like the
HDN base environment provides.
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
"""Self-extracting Stage 1 arena for the Health Data Nexus VM (single file).

Usage:
    python hdn_stage1_arena.py [benchmark CLI options...]

Extracts the bundled ``stage1/`` modules and ``run_stage1_benchmark.py`` next
to this file, then runs the benchmark with all forwarded CLI arguments.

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
    return root / "run_stage1_benchmark.py"


def main() -> int:
    root = Path(__file__).resolve().parent
    if not root.is_dir() or not (root / ".").is_dir():
        root = Path.cwd()
    args = [a for a in sys.argv[1:] if a != "--extract-only"]
    extract_only = "--extract-only" in sys.argv[1:]

    init = root / "stage1" / "__init__.py"
    if not init.exists() and not any(r.startswith("stage1/__init__") for r in FILES):
        init.parent.mkdir(parents=True, exist_ok=True)
        init.write_text(
            "\\"Stage 1 arena package (extracted by hdn_stage1_arena.py).\\n"
        )

    runner = _extract(root)
    if not runner.exists():
        print("[fatal] extraction failed: run_stage1_benchmark.py missing", file=sys.stderr)
        return 2
    if extract_only:
        print("[extract-only] done.")
        return 0

    print("[run] forwarding to run_stage1_benchmark.py ...")
    proc = subprocess.run([sys.executable, str(runner)] + args)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _payload(path: Path) -> str:
    raw = path.read_bytes()
    return base64.b64encode(gzip.compress(raw, mtime=0)).decode("ascii")


def build_bundle(
    stage1_dir: Path, runner: Path, output: Path
) -> Dict[str, object]:
    files: Dict[str, str] = {}
    if stage1_dir.is_dir():
        for py in sorted(stage1_dir.glob("*.py")):
            files[f"stage1/{py.name}"] = _payload(py)
    else:
        print(f"[warn] stage1 dir missing: {stage1_dir}", file=sys.stderr)
    if not any(k == "stage1/__init__.py" for k in files):
        # keep the package importable even if __init__.py was not globbed
        files["stage1/__init__.py"] = _payload_from_text(
            '"""Stage 1 arena package (bundled)."""\n'
        )
    if runner.exists():
        files["run_stage1_benchmark.py"] = _payload(runner)
    else:
        raise SystemExit(f"[fatal] runner not found: {runner}")

    for required in (
        "stage1/features_and_targets.py",
        "stage1/models_tabular_survival.py",
        "stage1/models_neural_and_ensemble.py",
    ):
        if required not in files:
            print(
                f"[warn] {required} not found - bundle will be incomplete",
                file=sys.stderr,
            )

    total_kb = sum(len(v) for v in files.values()) / 1024.0
    files_literal = repr(files)
    code = LAUNCHER_TEMPLATE.format(
        files_literal=files_literal,
        n_files=len(files),
        payload_kb=total_kb,
        built_utc=datetime.now(timezone.utc).isoformat(timespec="minutes"),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(code, encoding="utf-8")
    return {"output": output, "n_files": len(files), "kb": round(total_kb, 1)}


def _payload_from_text(text: str) -> str:
    return base64.b64encode(gzip.compress(text.encode("utf-8"), mtime=0)).decode("ascii")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage1-dir", default=str(SCRIPTS_DIR / "stage1"),
        help="folder with the stage1 *.py modules",
    )
    parser.add_argument(
        "--runner", default=str(SCRIPTS_DIR / "run_stage1_benchmark.py"),
        help="benchmark runner to embed",
    )
    parser.add_argument(
        "--output", default=str(SCRIPTS_DIR / "hdn_stage1_arena.py"),
        help="self-extracting launcher to write",
    )
    args = parser.parse_args(argv)
    info = build_bundle(
        Path(args.stage1_dir).resolve(),
        Path(args.runner).resolve(),
        Path(args.output).resolve(),
    )
    print(f"[bundle] wrote {info['output']} ({info['n_files']} files, {info['kb']} KB payload)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
