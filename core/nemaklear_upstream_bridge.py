"""
NemaKlear-Vision: Upstream Smartphone Colorimetry, Automated QC, and Errors-in-Variables (EIV) Bridge
Directly integrates with NKU-China 2026's frozen delivery files:
  - nku26-wiki/vendor/nemaklear-original/app/data/calibration.json
  - nku26-wiki/vendor/nemaklear-original/app/data/eco.json
  - nku26-wiki/vendor/nemaklear-original/app/data/endpoints.csv

Fixes 4 specific legacy gaps documented in NKU-China 2026's codebase:
  1. bridge.py L66-67: Populates `--saturated` and `--qc-failed` automatically from camera optics.
  2. endpoints.csv optical scale gap: Bridges smartphone CIE Lab delta_b* (with strip optical gain /
     470nm fluorescence mode) into 2026's exact blank-corrected A480 input space (x3, x18).
  3. calibration.py L60-61: Upgrades `fixed x` OLS interval to Errors-in-Variables (EIV) total variance:
         Var_total = Var_2026_OLS + beta_{1:2}^T @ Sigma_{x, cam+blank} @ beta_{1:2}
  4. eco.json decision safety: Evaluates Spanish greenhouse tomato Seinhorst loss & EUR/ha grade
     uncertainty across the 10 and 80 J2/100 cm^3 thresholds (0 / 220 / 2,700 EUR/ha).
"""

from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np

from generate_card import (
    CARD_W,
    CARD_H,
    REF_PATCHES,
    STRIP_ROIS,
    betaxanthin_level_to_srgb,
)
from nemaklear_cv import (
    srgb_to_linear,
    linear_to_srgb,
    srgb255_to_lab,
    detect_fiducials,
    deskew_card,
    fit_color_correction_matrix,
    patch_delta_e_breakdown,
    apply_ccm_to_image,
    _sample_roi_trimmed_mean,
)

# Self-contained path to untouched NKU-China 2026 frozen reference files (CC BY 4.0 attributed)
NKU26_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "nku26_reference"

# Exact Student-t 97.5th quantile for df = 6 (matches scipy.stats.t.ppf(0.975, 6) in calibration.py)
T_CRIT_DF6_975 = 2.4469118487916806


def load_nku26_models(data_dir: Path = NKU26_DATA_DIR) -> tuple[dict, dict]:
    """Load untouched NKU-China 2026 calibration.json and eco.json."""
    cal = json.loads((data_dir / "calibration.json").read_text(encoding="utf-8"))
    eco = json.loads((data_dir / "eco.json").read_text(encoding="utf-8"))
    return cal, eco


# ---------------------------------------------------------------------------
# 1. Exact Reproduction of NKU-China 2026 Eco (Seinhorst) & Calibration Math
# ---------------------------------------------------------------------------

def seinhorst_relative_yield(density: float, eco: dict) -> float:
    """Exact Seinhorst yield-loss model from NKU-China 2026 eco.json."""
    lf = eco["loss_function"]
    T = float(lf["tolerance_density"])
    m = float(lf["minimum_relative_yield"])
    z = float(lf["z"])
    if density <= T:
        return 1.0
    return m + (1.0 - m) * (z ** (density - T))


def evaluate_eco_tier(density: float, eco: dict) -> dict:
    """Evaluate NKU-China 2026 Spanish protected tomato tier & EUR/ha economics."""
    mid_th = float(eco["grade_thresholds"]["middle_from_density"])   # 10.0
    high_th = float(eco["grade_thresholds"]["high_from_density"])    # 80.0
    d = max(0.0, float(density))

    if d < mid_th:
        band, key = "低", "low"
    elif d < high_th:
        band, key = "中", "middle"
    else:
        band, key = "高", "high"

    ec = eco["economics"]
    gross_rev = float(ec["baseline_yield_kg_per_ha"]) * float(ec["price_per_kg"])
    rel_yield = seinhorst_relative_yield(d, eco)
    untreated_loss = gross_rev * (1.0 - rel_yield)

    tier_cfg = eco[key]
    uni_cfg = eco["without_test"]
    test_cost = float(ec["test_cost_per_ha"])

    # Net cost = residual yield loss + treatment cost (+ test cost for guided strategy)
    guided_total_cost = untreated_loss * (1.0 - float(tier_cfg["effect"]["avoided_loss_fraction"])) + float(tier_cfg["cost_per_ha"]) + test_cost
    uniform_total_cost = untreated_loss * (1.0 - float(uni_cfg["effect"]["avoided_loss_fraction"])) + float(uni_cfg["cost_per_ha"])
    net_benefit_vs_uniform = uniform_total_cost - guided_total_cost

    return {
        "band": band,
        "tier_key": key,
        "plan_name": tier_cfg["name"],
        "treatment_cost_eur_ha": float(tier_cfg["cost_per_ha"]),
        "relative_yield": rel_yield,
        "untreated_loss_eur_ha": untreated_loss,
        "net_benefit_vs_uniform_eur_ha": net_benefit_vs_uniform,
    }


def predict_nku26_with_eiv(
    x3: float,
    x18: float,
    cal: dict,
    eco: dict,
    sigma_x3: float = 0.0,
    sigma_x18: float = 0.0,
    rho_blank: float = 0.35,
    saturated: bool = False,
    qc_pass: bool = True,
) -> dict:
    """
    Run NKU-China 2026's exact calibration.py OLS model AND our Errors-in-Variables (EIV) upgrade.

    Args:
        x3, x18: Blank-corrected effective A480 for Channel 3 and Channel 18.
        sigma_x3, sigma_x18: Upstream camera + blank measurement std dev in A480 units.
        rho_blank: Positive correlation between x3 and x18 errors induced by sharing the same Blank ROI.
        saturated, qc_pass: Automated upstream CV QC flags (filling bridge.py L66-67).
    """
    beta = np.asarray(cal["coefficients"], dtype=np.float64)         # [beta0, beta3, beta18]
    cov_beta = np.asarray(cal["covariance"], dtype=np.float64)       # (3, 3)
    res_var = float(cal["residual_variance"])
    hull = np.asarray(cal["hull_equations"], dtype=np.float64)
    cal_lo, cal_hi = map(float, cal["calibration_density_range"])

    x = np.array([x3, x18], dtype=np.float64)
    a = np.array([1.0, x3, x18], dtype=np.float64)

    # 1. Exact 2026 point prediction & original fixed-x OLS 95% interval
    point = float(a @ beta)
    var_ols_2026 = float(res_var + a @ cov_beta @ a)
    radius_2026 = T_CRIT_DF6_975 * math.sqrt(max(var_ols_2026, 0.0))
    ci_2026 = [point - radius_2026, point + radius_2026]

    # 2. Upgraded Errors-in-Variables (EIV) input + blank noise propagation:
    #    Sigma_x includes shared Blank variance correlation rho_blank
    cov_x = np.array([
        [sigma_x3 ** 2, rho_blank * sigma_x3 * sigma_x18],
        [rho_blank * sigma_x3 * sigma_x18, sigma_x18 ** 2],
    ], dtype=np.float64)
    beta_slope = beta[1:]
    var_upstream_eiv = float(beta_slope @ cov_x @ beta_slope)
    var_total = var_ols_2026 + var_upstream_eiv
    radius_eiv = T_CRIT_DF6_975 * math.sqrt(max(var_total, 0.0))
    ci_eiv = [point - radius_eiv, point + radius_eiv]

    # 3. Domain & QC checks (100% consistent with NKU-China 2026 calibration.py L76-90)
    reasons = []
    if saturated:
        reasons.append("saturated")
    if not qc_pass:
        reasons.append("qc_failed")
    if np.any(hull[:, :2] @ x + hull[:, 2] > 1e-9):
        reasons.append("outside_joint_signal_hull")
    if not (cal_lo <= point <= cal_hi):
        reasons.append("outside_density_calibration")
    if point < 0:
        reasons.append("negative_density")

    # 4. Eco classification across physical EIV interval (matching bridge.py L32-56)
    mid_th = float(eco["grade_thresholds"]["middle_from_density"])
    high_th = float(eco["grade_thresholds"]["high_from_density"])

    def _classify_interval(lo_raw: float, hi_raw: float) -> dict:
        lo_p = max(0.0, lo_raw)
        hi_p = max(lo_p, hi_raw)
        pts = [lo_p, hi_p, max(0.0, point)]
        for th in (mid_th, high_th):
            if lo_p <= th <= hi_p:
                pts.append(th)
        bands = {evaluate_eco_tier(v, eco)["band"] for v in pts}
        ordered = [b for b in ("低", "中", "高") if b in bands]
        return {
            "point_grade": evaluate_eco_tier(point, eco)["band"],
            "possible_grades": ordered,
            "grade_uncertain": len(ordered) > 1,
            "physical_interval": [lo_p, hi_p],
        }

    eco_2026 = _classify_interval(ci_2026[0], ci_2026[1])
    eco_eiv = _classify_interval(ci_eiv[0], ci_eiv[1])
    eco_point = evaluate_eco_tier(point, eco)

    # Approximate probability of exceeding thresholds under normal EIV predictive distribution
    sd_total = math.sqrt(max(var_total, 1e-9))
    def _normal_sf(thresh: float) -> float:
        z = (thresh - point) / sd_total
        return 0.5 * math.erfc(z / math.sqrt(2.0))

    return {
        "density": point,
        "density_unit": cal["density_unit"],
        "protocol_id": cal["protocol_id"],
        "formal_interval_95_2026_fixed_x": ci_2026,
        "eiv_interval_95_upgraded": ci_eiv,
        "var_decomposition": {
            "ols_2026_var": var_ols_2026,
            "upstream_cam_blank_var": var_upstream_eiv,
            "upstream_share_pct": (var_upstream_eiv / max(var_total, 1e-12)) * 100.0,
        },
        "qc": {
            "qc_pass": qc_pass,
            "saturated": saturated,
            "within_calibration_range": len(reasons) == 0,
            "reasons": reasons,
        },
        "risk_2026_fixed_x": eco_2026,
        "risk_eiv_upgraded": eco_eiv,
        "eco_point": eco_point,
        "prob_middle_or_high": _normal_sf(mid_th),
        "prob_high": _normal_sf(high_th),
    }


# ---------------------------------------------------------------------------
# 2. Optical Physics Bridge: Effective A480 <-> Strip Color (Visible / Fluorescence)
# ---------------------------------------------------------------------------

# Strip pre-concentration / effective optical path amplification factor K_opt:
# In NKU-China 2026 endpoints.csv, liquid 1 cm Ch-3 spans [0, 0.0465] AU and Ch-18 spans [0, 0.00686] AU.
# On a freeze-dried porous strip (multiple Kubelka-Munk scattering + sample drying enrichment),
# an effective optical amplification factor (K_3 = 14x for Ch-3, K_18 = 85x for Ch-18, or fluorescence gain)
# maps the calibration range cleanly into the visible betaxanthin dynamic range (delta_b* in [0, 62]).
DEFAULT_OPTICAL_GAIN = {
    "Channel_3": 14.0,
    "Channel_18": 85.0,
}

# Precomputed exact monotonic Beer-Lambert curve: level in [0,1] <-> delta_b*
_LEVEL_GRID = np.linspace(0.0, 1.0, 401)
_BLANK_B = float(srgb255_to_lab(np.array(betaxanthin_level_to_srgb(0.0)))[2])
_DB_GRID = np.array([
    float(srgb255_to_lab(np.array(betaxanthin_level_to_srgb(lv)))[2]) - _BLANK_B
    for lv in _LEVEL_GRID
])


def a480_to_strip_srgb(a480_blank_corrected: float, channel: str) -> tuple[int, int, int]:
    """Convert NKU-China 2026 blank-corrected A480 -> physical strip sRGB color."""
    gain = DEFAULT_OPTICAL_GAIN[channel]
    level = float(np.clip(a480_blank_corrected * gain, 0.0, 1.0))
    return betaxanthin_level_to_srgb(level)


def delta_b_to_effective_a480(delta_b: float, channel: str) -> tuple[float, float]:
    """
    Invert calibrated CIE Lab delta_b* -> effective blank-corrected A480 AND local Jacobian d(A480)/d(delta_b*).
    Returns (a480_est, dA480_ddb).
    """
    gain = DEFAULT_OPTICAL_GAIN[channel]
    db_c = float(np.clip(delta_b, 0.0, float(_DB_GRID[-1]) - 0.1))
    level = float(np.interp(db_c, _DB_GRID, _LEVEL_GRID))
    # Local derivative via central difference on lookup curve
    eps = 0.5
    lvl_hi = float(np.interp(min(db_c + eps, float(_DB_GRID[-1])), _DB_GRID, _LEVEL_GRID))
    lvl_lo = float(np.interp(max(db_c - eps, 0.0), _DB_GRID, _LEVEL_GRID))
    dlevel_ddb = max((lvl_hi - lvl_lo) / (2.0 * eps), 1e-4)
    return level / gain, dlevel_ddb / gain


# ---------------------------------------------------------------------------
# 3. End-to-End Upstream Smartphone Photo -> 2026 Bridge Analyzer
# ---------------------------------------------------------------------------

def analyze_photo_for_nku26(
    img_rgb: np.ndarray,
    use_ccm: bool = True,
    qc_de_threshold: float = 4.5,
    sat_rgb_threshold: float = 249.0,
    override_corners: dict[str, tuple[float, float]] | None = None,
) -> dict:
    """
    Full upstream bridge from a raw smartphone photo to NKU-China 2026's exact calibration.json + eco.json.
    """
    cal, eco = load_nku26_models()

    # Step 1 & 2: Auto-detect 4 corners (or use manual touch-adjusted corners) & deskew
    corners = override_corners if override_corners is not None else detect_fiducials(img_rgb)
    deskewed = deskew_card(img_rgb, corners)

    # Step 3: Per-channel clip-aware CCM + automated QC metrics
    M, patch_dE = fit_color_correction_matrix(deskewed)
    calibrated = apply_ccm_to_image(deskewed, M)

    raw_s = {}
    cal_s = {}
    strip_saturated = False
    for key, _, x1, y1, x2, y2 in STRIP_ROIS:
        r_raw = _sample_roi_trimmed_mean(deskewed, x1, y1, x2, y2, inset=0.24)
        r_cal = _sample_roi_trimmed_mean(calibrated, x1, y1, x2, y2, inset=0.24)
        raw_s[key] = {"rgb": r_raw, "lab": srgb255_to_lab(r_raw)}
        cal_s[key] = {"rgb": r_cal, "lab": srgb255_to_lab(r_cal)}
        # Automated saturation detection on reaction & blank strips (feeds bridge.py --saturated!)
        # Flag saturated if Green/Blue clips on reaction strip, OR >=2 channels clip on any strip (incl. Blank).
        if (
            (key != "Blank" and (r_raw[1] >= sat_rgb_threshold or r_raw[2] >= sat_rgb_threshold))
            or int(np.sum(r_raw >= sat_rgb_threshold)) >= 2
        ):
            strip_saturated = True

    # Automated QC gate (feeds bridge.py --qc-failed!)
    qc_pass = (patch_dE <= qc_de_threshold) if use_ccm else True

    # Step 4: Extract CIE Lab delta_b* (calibrated vs raw)
    db3_cal = float(cal_s["Channel_3"]["lab"][2] - cal_s["Blank"]["lab"][2])
    db18_cal = float(cal_s["Channel_18"]["lab"][2] - cal_s["Blank"]["lab"][2])
    db3_raw = float(raw_s["Channel_3"]["lab"][2] - raw_s["Blank"]["lab"][2])
    db18_raw = float(raw_s["Channel_18"]["lab"][2] - raw_s["Blank"]["lab"][2])

    db3_used = max(0.0, db3_cal if use_ccm else db3_raw)
    db18_used = max(0.0, db18_cal if use_ccm else db18_raw)

    # Convert CIE Lab delta_b* -> effective blank-corrected A480 (x3, x18) + Jacobian
    x3, jac3 = delta_b_to_effective_a480(db3_used, "Channel_3")
    x18, jac18 = delta_b_to_effective_a480(db18_used, "Channel_18")

    # Estimate upstream color noise sigma_b (Lab units) -> propagate via Jacobian to sigma_x3, sigma_x18
    sigma_b = max(0.65, 0.55 * patch_dE + 0.45) if use_ccm else 6.8
    sigma_x3 = sigma_b * jac3
    sigma_x18 = sigma_b * jac18

    # Step 5: Plug into NKU-China 2026 exact model + EIV upgrade
    bridge_out = predict_nku26_with_eiv(
        x3=x3,
        x18=x18,
        cal=cal,
        eco=eco,
        sigma_x3=sigma_x3,
        sigma_x18=sigma_x18,
        saturated=strip_saturated,
        qc_pass=qc_pass,
    )

    return {
        "corners": corners,
        "deskewed": deskewed,
        "calibrated": calibrated,
        "patch_mean_dE": patch_dE,
        "patch_dE_breakdown": patch_delta_e_breakdown(deskewed, M),
        "sigma_b_lab": sigma_b,
        "delta_b_cal": (db3_cal, db18_cal),
        "delta_b_raw": (db3_raw, db18_raw),
        "effective_A480": {"x3": x3, "x18": x18, "sigma_x3": sigma_x3, "sigma_x18": sigma_x18},
        "bridge_result": bridge_out,
    }


if __name__ == "__main__":
    # Verify exact numerical agreement with NKU-China 2026 endpoints.csv row SIM-V4-T40-B80!
    cal, eco = load_nku26_models()
    # Exact values from nku26-wiki/.../endpoints.csv for True Mi=40, Ce=80:
    x3_ref = 0.018573073561473554
    x18_ref = 0.0026716787913429398
    out = predict_nku26_with_eiv(x3_ref, x18_ref, cal, eco, sigma_x3=0.0004, sigma_x18=0.00018)
    print("=== Exact Verification Against NKU-China 2026 (SIM-V4-T40-B80: True Mi=40, Ce=80) ===")
    print(f"Point Density: {out['density']:.2f} {out['density_unit']}")
    print(f"2026 Original Fixed-x 95% CI: [{out['formal_interval_95_2026_fixed_x'][0]:.1f}, {out['formal_interval_95_2026_fixed_x'][1]:.1f}] -> {out['risk_2026_fixed_x']['possible_grades']}")
    print(f"Upgraded EIV Total 95% CI:    [{out['eiv_interval_95_upgraded'][0]:.1f}, {out['eiv_interval_95_upgraded'][1]:.1f}] -> {out['risk_eiv_upgraded']['possible_grades']}")
    print(f"Upstream Noise Variance Share: {out['var_decomposition']['upstream_share_pct']:.1f}%")
    print(f"Eco Plan ({out['eco_point']['band']}): {out['eco_point']['plan_name']} ({out['eco_point']['treatment_cost_eur_ha']:.0f} EUR/ha)")
