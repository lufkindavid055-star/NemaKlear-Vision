"""Automated end-to-end verification of the WeChat Mini Program backend API."""

import base64
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
import urllib.request

from server import NemaKlearHandler, PROJECT_ROOT


def post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=20) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def post_multipart(url: str, field_name: str, file_path: Path, fields: dict[str, str]) -> dict:
    boundary = "----WeChatMiniProgramBoundary7MA4YWxkTrZu0gW"
    parts = []
    for k, v in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
            f"{v}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field_name}"; filename="{file_path.name}"\r\n'
        f"Content-Type: image/png\r\n\r\n".encode("utf-8")
        + file_path.read_bytes()
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), NemaKlearHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. GET /api/health
        with urllib.request.urlopen(f"{base}/api/health", timeout=10) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["ok"] is True
        assert len(health["presets"]) == 4
        print("[PASS] GET /api/health ->", health["protocol_id"])

        # 2. POST /api/preset (T40_B80 & T120_B200_SAT)
        r_mid = post_json(f"{base}/api/preset", {"preset_id": "T40_B80", "use_ccm": True})
        assert r_mid["ok"] is True
        assert r_mid["qc"]["qc_pass"] is True and r_mid["qc"]["saturated"] is False
        assert r_mid["eco"]["point_grade"] == "中"
        assert r_mid["previews"]["calibrated_base64"].startswith("data:image/jpeg;base64,")
        print(f"[PASS] POST /api/preset (T40_B80) -> density={r_mid['prediction']['density']} | EIV={r_mid['prediction']['ci95_eiv_upgraded']} | grade={r_mid['eco']['point_grade']}")

        r_sat = post_json(f"{base}/api/preset", {"preset_id": "T120_B200_SAT", "use_ccm": True})
        assert r_sat["qc"]["saturated"] is True and r_sat["qc"]["blocked"] is True
        assert "--saturated" in r_sat["qc"]["bridge_cli"]
        print(f"[PASS] POST /api/preset (T120_B200_SAT) -> blocked={r_sat['qc']['blocked']} | cli={r_sat['qc']['bridge_cli']}")

        # 3. POST /api/analyze (multipart/form-data mimicking wx.uploadFile)
        sample_png = PROJECT_ROOT / "assets" / "demo_samples" / "nku26_T120_B80_warm_HIGH.png"
        r_mp = post_multipart(f"{base}/api/analyze", "image", sample_png, {"use_ccm": "true"})
        assert r_mp["ok"] is True
        assert r_mp["eco"]["point_grade"] == "高"
        assert r_mp["qc"]["saturated"] is False
        print(f"[PASS] POST /api/analyze (wx.uploadFile multipart) -> density={r_mp['prediction']['density']} | dE={r_mp['qc']['patch_mean_dE']} | grade={r_mp['eco']['point_grade']}")

        # 4. POST /api/analyze (JSON base64 + manual corner override)
        b64 = base64.b64encode(sample_png.read_bytes()).decode("ascii")
        r_json = post_json(f"{base}/api/analyze", {
            "image_base64": f"data:image/png;base64,{b64}",
            "use_ccm": False,
            "corners": r_mp["corners"],
        })
        assert r_json["ok"] is True and r_json["colorimetry"]["use_ccm"] is False
        print(f"[PASS] POST /api/analyze (JSON + custom corners, CCM=off) -> density={r_json['prediction']['density']} | EIV={r_json['prediction']['ci95_eiv_upgraded']}")

        # 5. GET /api/card/printable
        with urllib.request.urlopen(f"{base}/api/card/printable", timeout=10) as resp:
            png_bytes = resp.read()
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        print(f"[PASS] GET /api/card/printable -> {len(png_bytes)} bytes PNG")

        print("\nALL 5 BACKEND API CONTRACT TESTS PASSED!")
    finally:
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
