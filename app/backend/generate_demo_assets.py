"""Generate synthetic demo assets for GlycoBridge (Canada-India hypoglycemia CDS).

Creates (idempotent, safe to re-run):
  app/backend/assets/sample_indian_lab_slip.png   PIL-drawn Indian lab report (mg/dL convention)
  app/backend/assets/sample_bedside_rounding.wav  spoken bedside rounding update (16 kHz 16-bit mono)

Zero-PHI: every value/name here is synthetic demo data. No Health Data Nexus
patient rows are ever copied into this workspace.

Run from repo root:  .venv/bin/python app/backend/generate_demo_assets.py
"""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LAB_SLIP_PNG = ASSETS_DIR / "sample_indian_lab_slip.png"
ROUNDING_WAV = ASSETS_DIR / "sample_bedside_rounding.wav"

# Font candidates on macOS; we fall back to ImageFont.load_default() if missing.
FONT_DIR = "/System/Library/Fonts/Supplemental"
FONT_PATHS = {
    "regular": [f"{FONT_DIR}/Arial.ttf", "/Library/Fonts/Arial.ttf"],
    "bold": [f"{FONT_DIR}/Arial Bold.ttf", f"{FONT_DIR}/Arial.ttf"],
    "mono": ["/System/Library/Fonts/Menlo.ttc", f"{FONT_DIR}/Courier New.ttf"],
}

# Draw at 2x and downscale with LANCZOS so text is anti-aliased and crisp.
SCALE = 2
FINAL_W = 1200
W = FINAL_W * SCALE  # working canvas width
M = 100 * SCALE  # page margin (200 at 2x -> 100 final)


def load_font(kind: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Try the kind's font paths at `size`, else ImageFont.load_default()."""
    for path in FONT_PATHS.get(kind, []):
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def text_w(draw: ImageDraw.ImageDraw, text: str, font) -> float:
    return draw.textlength(text, font=font)


# ------------------------------------------------------------------
# Laboratory report image (Indian mg/dL results convention)
# ------------------------------------------------------------------

COL_WIDTHS = (760, 340, 380, 520)  # TEST | RESULT | UNITS | REFERENCE (sums to W - 2*M)
ROW_H = 122

# (test, result, units, reference, abnormal?)  -- synthetic demo values
TABLE_ROWS = [
    ("Random Blood Glucose", "77", "mg/dL", "70 - 140", False),
    ("Creatinine", "2.65", "mg/dL", "0.7 - 1.3", True),
    ("HbA1c", "6.7", "%", "4.0 - 5.6", True),
    ("Albumin", "3.5", "g/dL", "3.5 - 5.2", True),
    ("Potassium", "4.9", "mEq/L", "3.5 - 5.0", False),
    ("eGFR", "19", "mL/min/1.73m2", "> 90", True),
]

INK = "#17202a"
GRID = "#9aa5b1"
RULE = "#2c3e50"
RED = "#c0392b"
BLUE = "#14375e"
ZEBRA = "#f2f6fa"
PANEL = "#eef2f6"


def render_lab_slip() -> Path:
    """Draw a crisp Indian lab report PNG (>=1100 px wide) with PIL."""
    f_head = load_font("bold", 46 * SCALE)
    f_sub = load_font("regular", 21 * SCALE)
    f_small = load_font("regular", 15 * SCALE)
    f_meta = load_font("regular", 19 * SCALE)
    f_table = load_font("mono", 19 * SCALE)
    f_table_head = load_font("bold", 19 * SCALE)
    f_value = load_font("bold", 21 * SCALE)
    f_note = load_font("regular", 17 * SCALE)
    f_foot = load_font("regular", 18 * SCALE)

    pad = 40  # cell padding at 2x (= 20 final)
    n_rows = len(TABLE_ROWS)

    est_h = 1500 * SCALE  # generous upper bound; we crop after drawing
    img = Image.new("RGB", (W, est_h), "white")
    d = ImageDraw.Draw(img)

    def center(text, font, y, color):
        x = (W - text_w(d, text, font)) / 2
        d.text((x, y), text, font=font, fill=color)
        return text_w(d, text, font)

    y = 90
    # --- Letterhead -------------------------------------------------
    center("Sunrise Diagnostics", f_head, y, BLUE)
    y += 92
    center("Mumbai, Maharashtra  —  24x7 Pathology Services", f_sub, y, "#334155")
    y += 50
    center(
        "Shop 4, Sunrise Chowk, S.V. Road, Andheri (West), Mumbai 400058, Maharashtra, India",
        f_small, y, "#5b6672",
    )
    y += 38
    center("Ph: +91 22 4058 2100  |  www.sunrisediagnostics.in  |  CRN: SYN-DEMO-0007", f_small, y, "#5b6672")
    y += 30
    d.line([(M, y), (W - M, y)], fill=BLUE, width=3 * SCALE // 2 * SCALE)
    y += 34
    center("CLINICAL PATHOLOGY REPORT", load_font("bold", 23 * SCALE), y, "#334155")
    y += 62

    # --- Patient block ----------------------------------------------
    panel_h = 92
    d.rounded_rectangle([M, y, W - M, y + panel_h], radius=10, fill=PANEL)
    patient = "Patient: Mr. Rajesh Patel   |   Age/Sex: 68/M   |   Collected: 10-Dec-2026 08:14"
    d.text((M + pad, y + 24), patient, font=f_meta, fill=INK)
    d.text(
        (M + pad, y + 24 + 40),
        "Specimen: Whole blood (fluoride oxalate + serum)   |   Report Status: Final",
        font=f_small, fill="#5b6672",
    )
    y += panel_h + 48

    # --- Results table ----------------------------------------------
    tw = sum(COL_WIDTHS)
    x0 = M
    col_x = [x0]
    for cw in COL_WIDTHS:
        col_x.append(col_x[-1] + cw)

    def cell_x(i):
        return col_x[i] + pad

    # Header row (filled)
    d.rectangle([x0, y, x0 + tw, y + ROW_H], fill=BLUE)
    headers = ("TEST", "RESULT", "UNITS", "REFERENCE RANGE")
    for i, htxt in enumerate(headers):
        if i == 1:  # right-align RESULT like its values
            tx = col_x[i + 1] - pad - text_w(d, htxt, f_table_head)
        else:
            tx = cell_x(i)
        d.text((tx, y + (ROW_H - 40) / 2), htxt, font=f_table_head, fill="white")
    y += ROW_H
    d.line([(x0, y), (x0 + tw, y)], fill=BLUE, width=2 * SCALE)

    # Data rows (zebra striped)
    for r, (test, result, units, ref, abnormal) in enumerate(TABLE_ROWS):
        fill = "white" if r % 2 else ZEBRA
        d.rectangle([x0, y, x0 + tw, y + ROW_H], fill=fill)
        ry = y + (ROW_H - 40) / 2
        d.text((cell_x(0), ry), test, font=f_table, fill=INK)
        shown = result + (" *" if abnormal else "")
        font_v = f_value if abnormal else load_font("mono", 19 * SCALE)
        color = RED if abnormal else INK
        tx = col_x[2] - pad - text_w(d, shown, font_v)
        d.text((tx, ry - 4), shown, font=font_v, fill=color)
        d.text((cell_x(2), ry), units, font=f_table, fill=INK)
        d.text((cell_x(3), ry), ref, font=f_table, fill=INK)
        d.line([(x0, y + ROW_H), (x0 + tw, y + ROW_H)], fill=GRID, width=2 * SCALE)
        y += ROW_H

    # Outer border + column separators
    tb_y0 = y - ROW_H * (n_rows + 1)
    d.rectangle([x0, tb_y0, x0 + tw, y], outline="#414a54", width=3 * SCALE // 2 * SCALE)
    for cx in col_x[1:-1]:
        d.line([(cx, tb_y0), (cx, y)], fill=GRID, width=2 * SCALE)

    y += 44
    d.text((cell_x(0), y), "* Abnormal", font=f_note, fill=RED)
    y += 52

    # --- Footer ------------------------------------------------------
    d.line([(M, y), (W - M, y)], fill=RULE, width=2 * SCALE)
    y += 36
    d.text((M, y), "Reported by: Dr. S. Mehta, MD Path   |   Report No: SD-2026-114872", font=f_foot, fill=INK)
    y += 52
    d.text(
        (M, y),
        "Synthetic sample report generated for the GlycoBridge demo (zero patient data). "
        "Results follow the Indian mg/dL reporting convention.",
        font=f_small, fill="#5b6672",
    )
    y += 70

    # Downscale for anti-aliasing and crop to content
    img = img.crop((0, 0, W, y))
    final = img.resize((W // SCALE, y // SCALE), Image.Resampling.LANCZOS)
    assert final.width >= 1100, f"lab slip too narrow: {final.width}px"

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    final.save(LAB_SLIP_PNG, "PNG", optimize=True)
    return LAB_SLIP_PNG


# ------------------------------------------------------------------
# Spoken bedside rounding update (16 kHz 16-bit mono WAV)
# ------------------------------------------------------------------

ROUNDING_SCRIPT = (
    "Bedside rounding update. Mrs. Gupta, 72, admitted with acute decompensated "
    "heart failure. Renal function has worsened: creatinine is now 234 micromoles "
    "per litre, and the estimated E G F R is 19. Random blood glucose this morning "
    "is 4.3 millimoles per litre, and H b A one C is 6.7 percent. She has had poor "
    "oral intake for the past three days. Her home regimen is glargine 16 units at "
    "night, metformin, and empagliflozin. The GlycoBridge model flags her at high "
    "hypoglycemia risk, peaking in the 8 to 24 hour window. Please review her "
    "diabetes regimen on today's rounds."
)


def is_valid_mono_wav(path: Path) -> bool:
    try:
        with wave.open(str(path), "rb") as wf:
            p = wf.getparams()
            return (p.nchannels == 1 and p.sampwidth == 2
                    and p.framerate == 16000 and p.nframes > 0)
    except Exception:
        return False


def synth_tts(path: Path) -> bool:
    """Use macOS `say` to render the rounding script; True on success."""
    if shutil.which("say") is None:
        return False
    try:
        subprocess.run(
            ["say", "-v", "Samantha", "-o", str(path),
             "--data-format=LEI16@16000", ROUNDING_SCRIPT],
            check=True, timeout=180,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except Exception:
        return False
    return is_valid_mono_wav(path)


def synth_backup_tone(path: Path) -> None:
    """Stdlib-only fallback: a soft, valid tone sequence so the file always exists."""
    rate = 16000
    config = [(392.0, 0.5), (494.0, 0.5), (587.33, 0.5), (494.0, 0.4), (392.0, 0.6)]
    attack, release = 0.04, 0.12
    samples: list[float] = []
    for freq, dur in config:
        n = int(rate * dur)
        for i in range(n):
            t = i / rate
            env = min(1.0, t / attack, (dur - t) / release)
            samples.append(0.30 * env * math.sin(2 * math.pi * freq * t))
    frames = b"".join(
        struct.pack("<h", int(max(-1.0, min(1.0, s)) * 32767)) for s in samples
    )
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(frames)


def render_rounding_wav() -> tuple[Path, str]:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    if ROUNDING_WAV.exists():
        ROUNDING_WAV.unlink()  # regenerate overwrites
    if synth_tts(ROUNDING_WAV):
        engine = "macOS say / Samantha (LEI16 @ 16000)"
    else:
        synth_backup_tone(ROUNDING_WAV)
        engine = "stdlib wave fallback tone sequence"
    return ROUNDING_WAV, engine


def main() -> None:
    png = render_lab_slip()
    wav, engine = render_rounding_wav()

    # --- Verify ------------------------------------------------------
    size_kb = png.stat().st_size / 1024
    if png.stat().st_size <= 30 * 1024:
        raise RuntimeError(f"PNG too small: {size_kb:.1f} KB (must be > 30 KB)")
    with Image.open(png) as im:
        w, h = im.size
    with wave.open(str(wav), "rb") as wf:
        p = wf.getparams()
    print(f"Wrote {png}  ({w}x{h}, {size_kb:.1f} KB)")
    print(f"Wrote {wav}  ({p.nframes / p.framerate:.1f}s, ch={p.nchannels}, "
          f"sampwidth={p.sampwidth * 8}bit, rate={p.framerate} Hz)  [{engine}]")


if __name__ == "__main__":
    main()
