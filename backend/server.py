"""
NemaKlear-Vision WeChat Mini Program Backend Server (Zero Extra Dependencies)
Runs on Python 3.11+ standard library + numpy + pillow (already installed).

Endpoints:
  GET  /api/health          -> Server status, protocol_id, preset list
  POST /api/analyze         -> Accepts multipart/form-data (wx.uploadFile, field='image')
                               OR application/json ({image_base64, use_ccm, corners})
  POST /api/preset          -> Runs built-in NKU-China 2026 endpoints.csv field scenario
  GET  /api/card/printable  -> Returns high-DPI printable calibration card PNG

Run:
  python d:\igem\miniprogram_backend\server.py --host 0.0.0.0 --port 8766
"""

from __future__ import annotations
import argparse
import base64
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import socket
import sys
import traceback

import numpy as np
from PIL import Image, ImageDraw, ImageOps

# Import core modules from sibling ../core directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = PROJECT_ROOT / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from generate_card import CARD_W, CARD_H, STRIP_ROIS, generate_card_image, betaxanthin_level_to_srgb
from nemaklear_cv import _sample_roi_trimmed_mean
from nemaklear_upstream_bridge import (
    load_nku26_models,
    a480_to_strip_srgb,
    analyze_photo_for_nku26,
)
from run_legacy_gap_benchmarks import LIGHTING_CONDITIONS, simulate_field_photo, load_endpoints_pairs


PRESET_META = {
    "T0_B80": {
        "title": "低危 · 田间阴影",
        "subtitle": "2026样本 SIM-V4-T0-B80 (真值 Mi=0, Ce=80)",
        "sample_id": "SIM-V4-T0-B80",
        "lighting": "Field Shadow (Dim 0.52x)",
    },
    "T40_B80": {
        "title": "中危 · 阴天冷光",
        "subtitle": "2026样本 SIM-V4-T40-B80 (真值 Mi=40, Ce=80)",
        "sample_id": "SIM-V4-T40-B80",
        "lighting": "Cool Overcast 8500K",
    },
    "T120_B80": {
        "title": "高危 · 暖光倾斜",
        "subtitle": "2026样本 SIM-V4-T120-B80 (真值 Mi=120, Ce=80)",
        "sample_id": "SIM-V4-T120-B80",
        "lighting": "Warm Tungsten 3000K",
    },
    "T120_B200_SAT": {
        "title": "闪光过曝 · 触发质控",
        "subtitle": "2026样本 SIM-V4-T120-B200 (自动触发 --saturated)",
        "sample_id": "SIM-V4-T120-B200",
        "lighting": "Phone Flash + Glare",
    },
}

_ENDPOINTS_LOOKUP = {r["sample_id"]: r for r in load_endpoints_pairs()}
_CAL_2026, _ECO_2026 = load_nku26_models()


def _encode_jpeg_b64(img_pil: Image.Image, max_width: int = 720, quality: int = 82) -> str:
    w, h = img_pil.size
    if w > max_width:
        nh = int(round(h * (max_width / w)))
        img_pil = img_pil.resize((max_width, nh), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img_pil.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _draw_raw_overlay(img_rgb: np.ndarray, corners: dict[str, tuple[float, float]]) -> Image.Image:
    pil = Image.fromarray(np.clip(img_rgb, 0, 255).astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(pil)
    order = ["TL", "TR", "BR", "BL"]
    pts = [tuple(corners[k]) for k in order]
    line_w = max(3, pil.width // 220)
    for i in range(4):
        draw.line([pts[i], pts[(i + 1) % 4]], fill=(20, 184, 166), width=line_w)
    r = max(10, pil.width // 60)
    for k, (cx, cy) in zip(order, pts):
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(245, 158, 11), outline=(255, 255, 255), width=2)
    return pil


def _draw_calibrated_overlay(card_rgb: np.ndarray) -> Image.Image:
    pil = Image.fromarray(np.clip(card_rgb, 0, 255).astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(pil)
    for _, _, x1, y1, x2, y2 in STRIP_ROIS:
        draw.rectangle([x1, y1, x2, y2], outline=(45, 212, 191), width=4)
    return pil


def _prepare_uploaded_image(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded JPEG/PNG, apply EXIF rotation, auto-orient portrait->landscape, cap size."""
    pil = Image.open(io.BytesIO(raw_bytes))
    pil = ImageOps.exif_transpose(pil).convert("RGB")
    w, h = pil.size
    if h > w:
        pil = pil.rotate(90, expand=True)
        w, h = pil.size
    max_dim = 1400
    if max(w, h) > max_dim:
        sc = max_dim / max(w, h)
        pil = pil.resize((int(round(w * sc)), int(round(h * sc))), Image.Resampling.LANCZOS)
    return np.asarray(pil, dtype=np.uint8)


def _format_api_response(img_rgb: np.ndarray, res: dict, use_ccm: bool, source_tag: str) -> dict:
    br = res["bridge_result"]
    qc = br["qc"]
    eff = res["effective_A480"]
    eco_pt = br["eco_point"]
    risk_eiv = br["risk_eiv_upgraded"]
    risk_26 = br["risk_2026_fixed_x"]

    flags = []
    if qc["saturated"]:
        flags.append("--saturated")
    if not qc["qc_pass"]:
        flags.append("--qc-failed")
    flag_str = (" " + " ".join(flags)) if flags else ""
    bridge_cli = (
        f"python bridge.py {eff['x3']:.6f} {eff['x18']:.6f} "
        f"--protocol-id {br['protocol_id']}{flag_str}"
    )

    # Swatch comparison list
    swatches = []
    for key, label, x1, y1, x2, y2 in STRIP_ROIS:
        raw_rgb = _sample_roi_trimmed_mean(res["deskewed"], x1, y1, x2, y2, inset=0.24)
        cal_rgb = _sample_roi_trimmed_mean(res["calibrated"], x1, y1, x2, y2, inset=0.24)
        if key == "Channel_3":
            db_val = res["delta_b_cal"][0] if use_ccm else res["delta_b_raw"][0]
            a480_mau = eff["x3"] * 1000.0
        elif key == "Channel_18":
            db_val = res["delta_b_cal"][1] if use_ccm else res["delta_b_raw"][1]
            a480_mau = eff["x18"] * 1000.0
        else:
            db_val = 0.0
            a480_mau = 0.0
        swatches.append({
            "channel": key,
            "label": label,
            "raw_rgb": [int(round(v)) for v in raw_rgb],
            "cal_rgb": [int(round(v)) for v in cal_rgb],
            "delta_b": round(float(db_val), 2),
            "a480_mAU": round(float(a480_mau), 3),
        })

    # Previews
    raw_overlay = _draw_raw_overlay(img_rgb, res["corners"])
    cal_overlay = _draw_calibrated_overlay(res["calibrated"] if use_ccm else res["deskewed"])

    h, w = img_rgb.shape[:2]
    return {
        "ok": True,
        "source": source_tag,
        "protocol_id": br["protocol_id"],
        "image_size": {"width": int(w), "height": int(h)},
        "corners": {k: [round(float(v[0]), 1), round(float(v[1]), 1)] for k, v in res["corners"].items()},
        "qc": {
            "qc_pass": bool(qc["qc_pass"]),
            "saturated": bool(qc["saturated"]),
            "blocked": bool(qc["saturated"] or (not qc["qc_pass"])),
            "within_calibration_range": bool(qc["within_calibration_range"]),
            "reasons": list(qc["reasons"]),
            "patch_mean_dE": round(float(res["patch_mean_dE"]), 2),
            "bridge_cli": bridge_cli,
        },
        "colorimetry": {
            "use_ccm": bool(use_ccm),
            "sigma_b_lab": round(float(res["sigma_b_lab"]), 2),
            "delta_b_cal": {
                "ch3": round(float(res["delta_b_cal"][0]), 2),
                "ch18": round(float(res["delta_b_cal"][1]), 2),
            },
            "delta_b_raw": {
                "ch3": round(float(res["delta_b_raw"][0]), 2),
                "ch18": round(float(res["delta_b_raw"][1]), 2),
            },
            "effective_A480": {
                "x3": round(float(eff["x3"]), 6),
                "x18": round(float(eff["x18"]), 6),
                "x3_mAU": round(float(eff["x3"] * 1000.0), 3),
                "x18_mAU": round(float(eff["x18"] * 1000.0), 3),
                "sigma_x3": round(float(eff["sigma_x3"]), 6),
                "sigma_x18": round(float(eff["sigma_x18"]), 6),
            },
            "swatches": swatches,
        },
        "prediction": {
            "density": round(float(br["density"]), 2),
            "density_unit": br["density_unit"],
            "ci95_2026_fixed_x": [round(float(v), 2) for v in br["formal_interval_95_2026_fixed_x"]],
            "ci95_eiv_upgraded": [round(float(v), 2) for v in br["eiv_interval_95_upgraded"]],
            "upstream_var_share_pct": round(float(br["var_decomposition"]["upstream_share_pct"]), 1),
            "prob_middle_or_high": round(float(br["prob_middle_or_high"]), 4),
            "prob_high": round(float(br["prob_high"]), 4),
        },
        "eco": {
            "scenario": "西班牙设施番茄 · 南方根结线虫 (Meloidogyne incognita)",
            "thresholds": {
                "middle_from": float(_ECO_2026["grade_thresholds"]["middle_from_density"]),
                "high_from": float(_ECO_2026["grade_thresholds"]["high_from_density"]),
            },
            "point_grade": eco_pt["band"],
            "tier_key": eco_pt["tier_key"],
            "plan_name": eco_pt["plan_name"],
            "treatment_cost_eur_ha": round(float(eco_pt["treatment_cost_eur_ha"]), 1),
            "relative_yield": round(float(eco_pt["relative_yield"]), 4),
            "net_benefit_vs_uniform_eur_ha": round(float(eco_pt["net_benefit_vs_uniform_eur_ha"]), 1),
            "possible_grades_2026": risk_26["possible_grades"],
            "possible_grades_eiv": risk_eiv["possible_grades"],
            "grade_uncertain": bool(risk_eiv["grade_uncertain"]),
        },
        "previews": {
            "raw_overlay_base64": _encode_jpeg_b64(raw_overlay, max_width=700, quality=80),
            "calibrated_base64": _encode_jpeg_b64(cal_overlay, max_width=700, quality=80),
        },
    }


def _parse_bool(val, default: bool = True) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() not in ("0", "false", "no", "off")


def _parse_corners(raw_val) -> dict[str, tuple[float, float]] | None:
    if not raw_val:
        return None
    obj = json.loads(raw_val) if isinstance(raw_val, str) else raw_val
    if isinstance(obj, dict) and all(k in obj for k in ("TL", "TR", "BR", "BL")):
        return {k: (float(obj[k][0]), float(obj[k][1])) for k in ("TL", "TR", "BR", "BL")}
    return None


def _parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, bytes]]:
    """Standard-library multipart/form-data parser (Python 3.11+ safe, no deprecated cgi)."""
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_default_policy).parsebytes(header + body)
    fields: dict[str, str] = {}
    files: dict[str, bytes] = {}
    if msg.is_multipart():
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            filename = part.get_filename()
            payload = part.get_payload(decode=True) or b""
            if not name:
                continue
            if filename is not None:
                files[name] = payload
            else:
                fields[name] = payload.decode("utf-8", errors="replace")
    return fields, files


def _build_preset_photo(preset_id: str) -> np.ndarray:
    meta = PRESET_META[preset_id]
    row = _ENDPOINTS_LOOKUP[meta["sample_id"]]
    card = generate_card_image({
        "Channel_3": a480_to_strip_srgb(row["x3"], "Channel_3"),
        "Channel_18": a480_to_strip_srgb(row["x18"], "Channel_18"),
        "Blank": betaxanthin_level_to_srgb(0.0),
    }, printable_blank=False)
    rng = np.random.default_rng(2026)
    return simulate_field_photo(card, LIGHTING_CONDITIONS[meta["lighting"]], rng)


class NemaKlearHandler(BaseHTTPRequestHandler):
    def _send_cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send_json(self, code: int, payload: dict):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self._send_cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_cors()
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/health":
            self._send_json(200, {
                "ok": True,
                "service": "NemaKlear-Vision MiniProgram Backend",
                "protocol_id": _CAL_2026["protocol_id"],
                "calibration_range": _CAL_2026["calibration_density_range"],
                "eco_thresholds": _ECO_2026["grade_thresholds"],
                "presets": [
                    {"id": k, "title": v["title"], "subtitle": v["subtitle"]}
                    for k, v in PRESET_META.items()
                ],
            })
            return

        if path == "/api/card/printable":
            png_path = PROJECT_ROOT / "assets" / "nemaklear_card_printable.png"
            if not png_path.exists():
                generate_card_image(printable_blank=True).save(png_path, dpi=(300, 300))
            data = png_path.read_bytes()
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self._send_json(404, {"ok": False, "error": f"Unknown GET endpoint: {path}"})

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 20 * 1024 * 1024:
                self._send_json(413, {"ok": False, "error": "Image too large (max 20 MB)"})
                return
            body = self.rfile.read(length)
            ctype = self.headers.get("Content-Type", "")

            if path == "/api/preset":
                req = json.loads(body.decode("utf-8")) if body else {}
                preset_id = req.get("preset_id", "T40_B80")
                if preset_id not in PRESET_META:
                    self._send_json(400, {"ok": False, "error": f"Invalid preset_id: {preset_id}"})
                    return
                use_ccm = _parse_bool(req.get("use_ccm"), True)
                corners = _parse_corners(req.get("corners"))
                img_rgb = _build_preset_photo(preset_id)
                res = analyze_photo_for_nku26(img_rgb, use_ccm=use_ccm, override_corners=corners)
                self._send_json(200, _format_api_response(img_rgb, res, use_ccm, f"preset:{preset_id}"))
                return

            if path == "/api/analyze":
                if "multipart/form-data" in ctype:
                    fields, files = _parse_multipart(ctype, body)
                    img_bytes = files.get("image") or files.get("file") or (next(iter(files.values())) if files else None)
                    if not img_bytes:
                        self._send_json(400, {"ok": False, "error": "Missing multipart file field 'image'"})
                        return
                    use_ccm = _parse_bool(fields.get("use_ccm"), True)
                    corners = _parse_corners(fields.get("corners"))
                else:
                    req = json.loads(body.decode("utf-8"))
                    b64 = req.get("image_base64", "")
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    if not b64:
                        self._send_json(400, {"ok": False, "error": "Missing image_base64"})
                        return
                    img_bytes = base64.b64decode(b64)
                    use_ccm = _parse_bool(req.get("use_ccm"), True)
                    corners = _parse_corners(req.get("corners"))

                img_rgb = _prepare_uploaded_image(img_bytes)
                res = analyze_photo_for_nku26(img_rgb, use_ccm=use_ccm, override_corners=corners)
                self._send_json(200, _format_api_response(img_rgb, res, use_ccm, "upload"))
                return

            self._send_json(404, {"ok": False, "error": f"Unknown POST endpoint: {path}"})
        except Exception as exc:
            traceback.print_exc()
            self._send_json(500, {"ok": False, "error": str(exc)})

    def log_message(self, fmt, *args):
        print(f"[NemaKlear-API] {self.address_string()} - {fmt % args}")


def _get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main():
    parser = argparse.ArgumentParser(description="NemaKlear-Vision WeChat Mini Program Backend")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()

    lan_ip = _get_lan_ip()
    server = ThreadingHTTPServer((args.host, args.port), NemaKlearHandler)
    print("=" * 68)
    print("  NemaKlear-Vision WeChat Mini Program Backend READY")
    print(f"  Local URL (WeChat DevTools):  http://127.0.0.1:{args.port}")
    print(f"  LAN URL (Real Phone Preview): http://{lan_ip}:{args.port}")
    print("  Endpoints:")
    print("    GET  /api/health")
    print("    POST /api/preset")
    print("    POST /api/analyze   (multipart/form-data 'image' OR JSON 'image_base64')")
    print("    GET  /api/card/printable")
    print("=" * 68)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[NemaKlear-API] Shutting down cleanly.")
        server.server_close()


if __name__ == "__main__":
    main()
