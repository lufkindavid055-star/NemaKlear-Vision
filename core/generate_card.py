"""
NemaKlear 2.0 - Printable Field Calibration Card Generator
Generates a high-DPI test card with:
  - 4 high-contrast fiducial corner markers (for automatic homography deskew)
  - 6 standardized reference color patches (White, Mid-Gray, Black, Low/Mid/High Yellow)
  - 3 strip reaction windows: Channel A (GPR2-N84V), Channel B (GPR2-V368R), Blank
Also supports rendering synthetic test-strip colors onto the card for benchmarking.
"""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Canonical card coordinate space (pixels at 300 DPI equivalent: 1200 x 800, 4" x 2.67")
CARD_W = 1200
CARD_H = 800

# 4 Fiducial corner marker centers (x, y) in canonical space
FIDUCIAL_CENTERS = {
    "TL": (90, 90),
    "TR": (1110, 90),
    "BR": (1110, 710),
    "BL": (90, 710),
}
FIDUCIAL_HALF = 44  # 88x88 outer black square

# 6 Reference Color Patches: (name, x1, y1, x2, y2, sRGB_tuple)
# Carefully chosen to span neutral luminance (W/G/K) + yellow chromaticity (betaxanthin b* axis)
REF_PATCHES = [
    ("White",      185, 190, 305, 270, (242, 242, 240)),
    ("MidGray",    185, 290, 305, 370, (132, 132, 130)),
    ("Black",      185, 390, 305, 470, (32,  32,  34)),
    ("YellowLow",  185, 490, 305, 570, (242, 232, 168)),
    ("YellowMid",  185, 590, 305, 670, (238, 206, 78)),
    ("YellowHigh", 330, 590, 450, 670, (226, 174, 24)),
]

# 3 Test Strip Reaction Windows: (name, label, x1, y1, x2, y2)
# Directly aligned with NKU-China 2026 calibration.json (x3, x18, blank-corrected A480)
STRIP_ROIS = [
    ("Channel_3",  "Ch-3: ascr#3 / Ce Background Ref", 520, 220, 980, 315),
    ("Channel_18", "Ch-18: ascr#18 / Mi Target Strip", 520, 375, 980, 470),
    ("Blank",      "Blank Control (Soil Matrix Ref)",  520, 530, 980, 625),
]


def _load_font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/msyh.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_fiducial(draw: ImageDraw.ImageDraw, cx: int, cy: int):
    """Draw a QR-style concentric black-white-black square finder marker."""
    r1 = FIDUCIAL_HALF       # 44 -> 88px outer black
    r2 = int(r1 * 0.68)      # 30 -> 60px white ring
    r3 = int(r1 * 0.38)      # 17 -> 34px inner black core
    draw.rectangle([cx - r1, cy - r1, cx + r1, cy + r1], fill=(15, 15, 18))
    draw.rectangle([cx - r2, cy - r2, cx + r2, cy + r2], fill=(248, 248, 248))
    draw.rectangle([cx - r3, cy - r3, cx + r3, cy + r3], fill=(15, 15, 18))


def betaxanthin_level_to_srgb(level: float) -> tuple[int, int, int]:
    """
    Physically inspired paper-strip color model for Betaxanthin / Riboflavin yellow pigment.
    level in [0.0, 1.0]: 0 = wet blank filter paper, 1 = saturated betaxanthin yellow.
    Follows Beer-Lambert absorption primarily in the blue channel (~470 nm) with minor green tail.
    """
    lvl = float(np.clip(level, 0.0, 1.0))
    # Blank damp filter paper reflectance in linear RGB
    base_lin = np.array([0.88, 0.87, 0.84], dtype=np.float64)
    # Betaxanthin absorption coefficients (strongest in blue, slight in green, minimal in red)
    k_abs = np.array([0.08, 0.42, 3.85], dtype=np.float64)
    lin = base_lin * np.exp(-k_abs * lvl)
    # Convert linear RGB -> sRGB
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (np.clip(lin, 1e-9, 1.0) ** (1.0 / 2.4)) - 0.055)
    rgb = np.clip(np.round(srgb * 255.0), 0, 255).astype(int)
    return int(rgb[0]), int(rgb[1]), int(rgb[2])


def generate_card_image(
    strip_colors: dict[str, tuple[int, int, int]] | None = None,
    printable_blank: bool = True,
) -> Image.Image:
    """
    Render the NemaKlear 2.0 calibration card.
    If printable_blank=True and strip_colors is None, reaction windows are clean white slots
    ready to print and place physical filter strips onto.
    """
    img = Image.new("RGB", (CARD_W, CARD_H), (247, 248, 250))
    draw = ImageDraw.Draw(img)

    # Outer subtle border
    draw.rectangle([18, 18, CARD_W - 18, CARD_H - 18], outline=(205, 212, 222), width=3)

    # Draw 4 fiducial markers
    for cx, cy in FIDUCIAL_CENTERS.values():
        _draw_fiducial(draw, cx, cy)

    # Header
    f_title = _load_font(34)
    f_sub = _load_font(20)
    f_label = _load_font(18)
    f_small = _load_font(15)

    draw.text((185, 58), "NemaKlear-Vision  |  Upstream Field Calibration Card", fill=(20, 34, 58), font=f_title)
    draw.text(
        (185, 102),
        "NKU-China 2026 Bridge Plugin  •  Protocol: SIM_V4_MI1TO10_CE10TO1_Q1_8H_A480",
        fill=(92, 104, 122),
        font=f_sub,
    )
    draw.line([(185, 142), (1015, 142)], fill=(210, 216, 226), width=2)

    # Reference color patches section
    draw.text((185, 158), "COLOR REFERENCE PATCHES", fill=(55, 68, 88), font=f_label)
    for name, x1, y1, x2, y2, rgb in REF_PATCHES:
        draw.rectangle([x1, y1, x2, y2], fill=rgb, outline=(120, 128, 140), width=2)
        text_col = (240, 240, 240) if sum(rgb) < 300 else (35, 40, 50)
        draw.text((x1 + 8, y1 + 8), name, fill=text_col, font=f_small)

    # Test strip reaction windows section
    draw.text((520, 158), "DUAL-CHANNEL YEAST TEST STRIPS", fill=(55, 68, 88), font=f_label)
    default_fill = (242, 243, 245) if printable_blank else betaxanthin_level_to_srgb(0.0)

    for key, label, x1, y1, x2, y2 in STRIP_ROIS:
        draw.text((x1, y1 - 26), label, fill=(36, 48, 68), font=f_label)
        fill_col = strip_colors.get(key, default_fill) if strip_colors else default_fill
        # Outer slot frame
        draw.rectangle([x1, y1, x2, y2], fill=fill_col, outline=(70, 82, 100), width=3)
        if printable_blank and not strip_colors:
            draw.text((x1 + 145, y1 + 36), "[ Place Freeze-Dried Strip Here ]", fill=(140, 150, 165), font=f_small)

    # Footer guidance
    draw.text(
        (185, 705),
        "Usage: Place strips flat in slots -> Capture photo with all 4 corner markers visible -> Run nemaklear_cv.py / demo.html",
        fill=(95, 106, 124),
        font=f_small,
    )
    return img


def main():
    out_dir = Path(__file__).resolve().parent.parent / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    card = generate_card_image(printable_blank=True)
    png_path = out_dir / "nemaklear_card_printable.png"
    pdf_path = out_dir / "nemaklear_card_printable.pdf"
    card.save(png_path, dpi=(300, 300))
    card.save(pdf_path, "PDF", resolution=300.0)
    print(f"[OK] Saved printable card:\n  - {png_path}\n  - {pdf_path}")


if __name__ == "__main__":
    main()
