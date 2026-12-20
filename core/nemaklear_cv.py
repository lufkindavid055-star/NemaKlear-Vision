"""
NemaKlear 2.0 - Field-Robust Color Calibration & Dual-Channel Bayesian Inversion Engine
Pure NumPy + Pillow implementation (zero heavy external dependencies).

Pipeline:
  1. Automatic 4-corner fiducial marker detection (works under lighting & perspective tilt)
  2. DLT Homography perspective deskew to canonical 1200x800 card space
  3. Reference patch sampling -> Linear-RGB Color Correction Matrix (affine CCM with ridge regularization)
  4. Conversion to device-independent CIE Lab color space -> extract b* (blue-yellow) & DeltaE
  5. Dual-Channel Bayesian / Monte Carlo Inversion:
       Separates Plant-Parasitic Nematodes (PPN, ascr#18-rich) from Free-Living background (ascr#3-rich),
       propagates color + model uncertainty -> outputs PPN density, 95% CI, and 3-tier farm action alert.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from PIL import Image

from generate_card import (
    CARD_W,
    CARD_H,
    FIDUCIAL_CENTERS,
    REF_PATCHES,
    STRIP_ROIS,
)


# ---------------------------------------------------------------------------
# 1. Color Space Math (sRGB <-> Linear RGB <-> XYZ <-> CIE Lab)
# ---------------------------------------------------------------------------

def srgb_to_linear(srgb_01: np.ndarray) -> np.ndarray:
    x = np.clip(srgb_01, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * (np.maximum(x, 1e-12) ** (1.0 / 2.4)) - 0.055)


def linear_rgb_to_lab(lin_rgb: np.ndarray) -> np.ndarray:
    """Convert linear sRGB (..., 3) in [0, 1] to CIE Lab (D65 illuminant)."""
    # sRGB -> XYZ (D65)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float64)
    xyz = np.tensordot(lin_rgb, M.T, axes=([-1], [0]))
    # Normalize by D65 white point
    ref_white = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    xyz_n = xyz / ref_white

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz_n > eps, np.cbrt(np.maximum(xyz_n, 1e-12)), (kappa * xyz_n + 16.0) / 116.0)

    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def srgb255_to_lab(rgb255: np.ndarray) -> np.ndarray:
    return linear_rgb_to_lab(srgb_to_linear(np.asarray(rgb255, dtype=np.float64) / 255.0))


# ---------------------------------------------------------------------------
# 2. Automatic 4-Corner Fiducial Detection & Homography Deskew
# ---------------------------------------------------------------------------

def _box_mean(integral: np.ndarray, cx: np.ndarray, cy: np.ndarray, half: float) -> np.ndarray:
    """Mean gray value in square [cx-half, cx+half) x [cy-half, cy+half) via integral image."""
    H = integral.shape[0] - 1
    W = integral.shape[1] - 1
    x0 = np.clip(np.round(cx - half).astype(int), 0, W)
    x1 = np.clip(np.round(cx + half).astype(int), 0, W)
    y0 = np.clip(np.round(cy - half).astype(int), 0, H)
    y1 = np.clip(np.round(cy + half).astype(int), 0, H)
    total = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
    area = np.maximum((x1 - x0) * (y1 - y0), 1)
    return total / area


def _fiducial_candidates(gray: np.ndarray, max_candidates: int = 24) -> list[tuple[float, float, float, float]]:
    """
    Multi-scale template search for the concentric black-white-black square marker
    (outer half-size r, white ring 0.68r, black core 0.38r; see generate_card._draw_fiducial).
    Score = contrast of the white ring against both the outer ring and the core, so long
    thin dark structures (title text, calibration bars, strip-slot borders) score poorly
    compared with a real marker. Returns [(score, cx, cy, r), ...] after non-max suppression.
    """
    H, W = gray.shape
    integral = np.zeros((H + 1, W + 1), dtype=np.float64)
    integral[1:, 1:] = np.cumsum(np.cumsum(gray, axis=0), axis=1)

    min_dim = min(H, W)
    radii = []
    r = max(7.0, 0.016 * min_dim)
    while r <= 0.095 * min_dim:
        radii.append(r)
        r *= 1.18

    raw: list[tuple[float, float, float, float]] = []
    for r in radii:
        stride = max(2.0, r / 5.0)
        xs = np.arange(r, W - r + 1, stride)
        ys = np.arange(r, H - r + 1, stride)
        if len(xs) == 0 or len(ys) == 0:
            continue
        gx, gy = np.meshgrid(xs, ys)
        gx = gx.ravel()
        gy = gy.ravel()
        outer = _box_mean(integral, gx, gy, r)
        white_box = _box_mean(integral, gx, gy, 0.68 * r)
        core = _box_mean(integral, gx, gy, 0.38 * r)
        # Ring means recovered from nested box means (areas scale with half-size^2)
        white_ring = (white_box * 0.68**2 - core * 0.38**2) / (0.68**2 - 0.38**2)
        outer_ring = (outer - white_box * 0.68**2) / (1.0 - 0.68**2)
        score = (white_ring - outer_ring) + (white_ring - core)
        # Keep local peaks above a contrast floor; text strokes rarely exceed ~60 here
        keep = score > 55.0
        for s, x, y in zip(score[keep], gx[keep], gy[keep]):
            raw.append((float(s), float(x), float(y), float(r)))

    raw.sort(reverse=True)
    picked: list[tuple[float, float, float, float]] = []
    for cand in raw:
        _, x, y, r = cand
        if all((x - px) ** 2 + (y - py) ** 2 > (1.1 * max(r, pr)) ** 2 for _, px, py, pr in picked):
            picked.append(cand)
            if len(picked) >= max_candidates:
                break
    return picked


def _order_quad(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Order 4 points cyclically around their centroid."""
    cx = sum(p[0] for p in points) / 4.0
    cy = sum(p[1] for p in points) / 4.0
    return sorted(points, key=lambda p: np.arctan2(p[1] - cy, p[0] - cx))


def _quad_geometry_penalty(quad: list[tuple[float, float]]) -> float | None:
    """
    Penalty for a candidate marker quad vs the canonical marker-center rectangle
    (1020 x 620 px in card space, aspect 1.645). None if geometrically implausible.
    """
    sides = []
    for i in range(4):
        x1, y1 = quad[i]
        x2, y2 = quad[(i + 1) % 4]
        sides.append(float(np.hypot(x2 - x1, y2 - y1)))
    if min(sides) < 30.0:
        return None
    long_side = (sides[0] + sides[2]) / 2.0
    short_side = (sides[1] + sides[3]) / 2.0
    if long_side < short_side:
        long_side, short_side = short_side, long_side
    aspect = long_side / short_side
    if not (1.25 <= aspect <= 2.15):
        return None
    # Opposite sides should match (perspective allows moderate mismatch)
    opp = abs(sides[0] - sides[2]) / max(sides[0], sides[2]) + abs(sides[1] - sides[3]) / max(sides[1], sides[3])
    if opp > 0.85:
        return None
    # Interior angles near 90 degrees
    angle_pen = 0.0
    for i in range(4):
        ax, ay = quad[i][0] - quad[i - 1][0], quad[i][1] - quad[i - 1][1]
        bx, by = quad[(i + 1) % 4][0] - quad[i][0], quad[(i + 1) % 4][1] - quad[i][1]
        cosang = (ax * bx + ay * by) / max(np.hypot(ax, ay) * np.hypot(bx, by), 1e-9)
        angle_pen += abs(float(np.degrees(np.arccos(np.clip(cosang, -1, 1)))) - 90.0)
    if angle_pen > 110.0:
        return None
    return abs(np.log(aspect / 1.645)) * 220.0 + opp * 90.0 + angle_pen * 0.9


def _orient_corners(img_rgb: np.ndarray, quad: list[tuple[float, float]]) -> dict[str, tuple[float, float]]:
    """
    The four markers are identical, so a detected quad has 4 possible rotations.
    Deskew each rotation and keep the one whose reference-patch ROIs best match the
    expected patch colours (patches sit on the left of the canonical card). This makes
    detection work for photos taken rotated 90/180/270 degrees.
    """
    keys = ["TL", "TR", "BR", "BL"]
    # Cyclic order from _order_quad may start anywhere and run either direction
    # depending on image y-axis; enumerate rotations of both windings.
    windings = [quad, [quad[0], quad[3], quad[2], quad[1]]]
    best: tuple[float, dict[str, tuple[float, float]]] | None = None
    for winding in windings:
        for shift in range(4):
            rotated = [winding[(i + shift) % 4] for i in range(4)]
            corners = {k: rotated[i] for i, k in enumerate(keys)}
            deskewed = deskew_card(img_rgb, corners)
            err = 0.0
            for _, x1, y1, x2, y2, rgb_true in REF_PATCHES:
                obs = _sample_roi_trimmed_mean(deskewed, x1, y1, x2, y2, inset=0.25)
                err += float(np.linalg.norm(srgb255_to_lab(obs) - srgb255_to_lab(np.array(rgb_true, dtype=float))))
            if best is None or err < best[0]:
                best = (err, corners)
    assert best is not None
    return best[1]


def detect_fiducials(img_rgb: np.ndarray) -> dict[str, tuple[float, float]]:
    """
    Detect the 4 concentric fiducial markers anywhere in the frame, at any card
    rotation (0/90/180/270 deg) and with the card occupying only part of the frame
    (e.g. an A4 print sheet). Falls back to the legacy per-quadrant dark-centroid
    search if the template search finds no plausible quad.
    """
    from itertools import combinations

    H, W, _ = img_rgb.shape
    gray = 0.299 * img_rgb[..., 0] + 0.587 * img_rgb[..., 1] + 0.114 * img_rgb[..., 2]
    candidates = _fiducial_candidates(gray)
    if len(candidates) >= 4:
        best: tuple[float, list[tuple[float, float]]] | None = None
        for combo in combinations(candidates[:16], 4):
            quad = _order_quad([(c[1], c[2]) for c in combo])
            penalty = _quad_geometry_penalty(quad)
            if penalty is None:
                continue
            total = sum(c[0] for c in combo) - penalty
            if best is None or total > best[0]:
                best = (total, quad)
        if best is not None:
            return _orient_corners(img_rgb, best[1])

    quadrants = {
        "TL": (0, int(W * 0.36), 0, int(H * 0.42)),
        "TR": (int(W * 0.64), W, 0, int(H * 0.42)),
        "BR": (int(W * 0.64), W, int(H * 0.58), H),
        "BL": (0, int(W * 0.36), int(H * 0.58), H),
    }

    detected = {}
    for key, (x0, x1, y0, y1) in quadrants.items():
        patch = gray[y0:y1, x0:x1]
        lo, hi = np.percentile(patch, [2, 95])
        thresh = lo + 0.30 * max(hi - lo, 15.0)
        dark_mask = patch < thresh

        ys, xs = np.nonzero(dark_mask)
        if len(xs) < 25:
            fx, fy = FIDUCIAL_CENTERS[key]
            detected[key] = (fx * W / CARD_W, fy * H / CARD_H)
            continue

        margin_x = max(4, int(W * 0.015))
        margin_y = max(4, int(H * 0.015))
        gx = xs + x0
        gy = ys + y0
        inner = (gx > margin_x) & (gx < W - margin_x) & (gy > margin_y) & (gy < H - margin_y)
        if np.sum(inner) > 25:
            gx, gy = gx[inner], gy[inner]

        cx, cy = float(np.median(gx)), float(np.median(gy))
        rad = max(20.0, 0.065 * max(W, H))
        for _ in range(3):
            dist2 = (gx - cx) ** 2 + (gy - cy) ** 2
            inliers = dist2 < rad ** 2
            if np.sum(inliers) < 15:
                break
            cx, cy = float(np.mean(gx[inliers])), float(np.mean(gy[inliers]))
            rad *= 0.85

        detected[key] = (cx, cy)

    return detected


def compute_homography(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """
    Compute 3x3 Homography matrix H mapping dst_pts -> src_pts (or vice versa) via normalized DLT.
    src_pts, dst_pts: shape (4, 2). Returns H such that dst ~ H @ src (homogeneous).
    """
    A = []
    for (x, y), (u, v) in zip(src_pts, dst_pts):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    A = np.asarray(A, dtype=np.float64)
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]


def deskew_card(img_rgb: np.ndarray, corners: dict[str, tuple[float, float]]) -> np.ndarray:
    """Warp input image into canonical (CARD_H, CARD_W, 3) using inverse homography & bilinear sampling."""
    keys = ["TL", "TR", "BR", "BL"]
    dst_pts = np.array([FIDUCIAL_CENTERS[k] for k in keys], dtype=np.float64)
    src_pts = np.array([corners[k] for k in keys], dtype=np.float64)

    # Compute H mapping canonical (dst) -> raw image (src) for inverse warping
    H_inv = compute_homography(dst_pts, src_pts)

    # PIL Image.transform(PERSPECTIVE) expects the 8 coefficients of inverse transform
    coeffs = (
        H_inv[0, 0], H_inv[0, 1], H_inv[0, 2],
        H_inv[1, 0], H_inv[1, 1], H_inv[1, 2],
        H_inv[2, 0], H_inv[2, 1],
    )
    pil_in = Image.fromarray(img_rgb.astype(np.uint8))
    pil_out = pil_in.transform((CARD_W, CARD_H), Image.Transform.PERSPECTIVE, coeffs, resample=Image.Resampling.BICUBIC)
    return np.asarray(pil_out, dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Color Correction Matrix (CCM) in Linear RGB + CIE Lab Extraction
# ---------------------------------------------------------------------------

def _sample_roi_trimmed_mean(img_rgb: np.ndarray, x1: int, y1: int, x2: int, y2: int, inset: float = 0.22) -> np.ndarray:
    """Sample inner region of ROI using 10%-90% trimmed mean to reject border/specularity artifacts."""
    dx = int((x2 - x1) * inset)
    dy = int((y2 - y1) * inset)
    crop = img_rgb[y1 + dy:y2 - dy, x1 + dx:x2 - dx].reshape(-1, 3)
    lo = np.percentile(crop, 10, axis=0)
    hi = np.percentile(crop, 90, axis=0)
    mask = np.all((crop >= lo) & (crop <= hi), axis=1)
    if np.sum(mask) < 10:
        return np.median(crop, axis=0)
    return np.mean(crop[mask], axis=0)


def fit_color_correction_matrix(card_rgb: np.ndarray, ridge_lambda: float = 0.02) -> tuple[np.ndarray, float]:
    """
    Fit a full affine Color Correction Matrix M (4, 3) in sRGB space:
        rgb_true ≈ [rgb_obs, 1] @ M
    Regularized toward the identity transform. A full matrix (vs the previous
    per-channel diagonal fit in linear RGB) can undo the cross-channel hue shifts
    that real printing + phone cameras introduce; on printed-card photos the old
    diagonal model lifted the Black patch to ~(90, 105, 90) and left patch-mean
    DeltaE around 13-15, while this model brings it to roughly 5-8 and keeps the
    synthetic demo samples near DeltaE 1.5. The ridge strength was chosen on those
    real photos + demo samples: much weaker overfits the 6 patches and extrapolates
    badly to saturated strip colours, much stronger under-corrects.
    Channel-wise highlight-clipping rejection is kept: a patch with a clipped
    channel is down-weighted so flash/warm-light clipping cannot skew the fit.
    Returns (M (4,3), mean_patch_deltaE_after_calibration).
    """
    obs_rgb_list = []
    true_rgb_list = []
    for _, x1, y1, x2, y2, rgb_true in REF_PATCHES:
        obs_rgb_list.append(_sample_roi_trimmed_mean(card_rgb, x1, y1, x2, y2, inset=0.25))
        true_rgb_list.append(np.array(rgb_true, dtype=np.float64))

    obs = np.array(obs_rgb_list) / 255.0    # (6, 3)
    true = np.array(true_rgb_list) / 255.0  # (6, 3)

    clipped = np.any((np.array(obs_rgb_list) >= 249.0) | (np.array(obs_rgb_list) <= 3.0), axis=1)
    w = np.where(clipped, 0.05, 1.0)
    X = np.hstack([obs, np.ones((len(REF_PATCHES), 1))])  # (6, 4)
    prior = np.vstack([np.eye(3), np.zeros((1, 3))])
    reg = np.diag([ridge_lambda, ridge_lambda, ridge_lambda, ridge_lambda * 0.1])
    Xw = X * np.sqrt(w)[:, None]
    yw = true * np.sqrt(w)[:, None]
    M = np.linalg.solve(Xw.T @ Xw + reg, Xw.T @ yw + reg @ prior)

    pred = np.clip(X @ M, 0.0, 1.0) * 255.0
    dEs = np.linalg.norm(srgb255_to_lab(pred) - srgb255_to_lab(np.array(true_rgb_list)), axis=1)
    mean_dE = float(np.mean(dEs[~clipped])) if np.any(~clipped) else float(np.mean(dEs))
    return M, mean_dE


def patch_delta_e_breakdown(card_rgb: np.ndarray, M: np.ndarray) -> dict[str, float]:
    """
    Per-patch DeltaE after calibration, split into neutral (White/MidGray/Black)
    and chromatic (yellow) means. Printed yellow patches sit near the printer
    gamut edge, so their residual is systematically larger than the neutrals';
    reporting both keeps that visible instead of hiding it in one mean.
    """
    per_patch: dict[str, float] = {}
    for name, x1, y1, x2, y2, rgb_true in REF_PATCHES:
        obs = _sample_roi_trimmed_mean(card_rgb, x1, y1, x2, y2, inset=0.25)
        pred = np.clip(np.hstack([obs / 255.0, [1.0]]) @ M, 0.0, 1.0) * 255.0
        per_patch[name] = float(np.linalg.norm(srgb255_to_lab(pred) - srgb255_to_lab(np.array(rgb_true, dtype=float))))
    neutral = [per_patch[n] for n in ("White", "MidGray", "Black")]
    chromatic = [per_patch[n] for n in ("YellowLow", "YellowMid", "YellowHigh")]
    return {
        "per_patch": per_patch,
        "neutral_mean_dE": float(np.mean(neutral)),
        "chromatic_mean_dE": float(np.mean(chromatic)),
        "mean_dE": float(np.mean(list(per_patch.values()))),
    }


def apply_ccm_to_image(card_rgb: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Apply affine sRGB CCM M (4,3) to an entire card image (H,W,3) in [0,255]."""
    flat = card_rgb.reshape(-1, 3) / 255.0
    corr = flat @ M[:3, :] + M[3, :]
    return (np.clip(corr, 0.0, 1.0) * 255.0).reshape(card_rgb.shape)


# ---------------------------------------------------------------------------
# 4. Dual-Channel Competitive Binding + Bayesian/MC Uncertainty Inversion
# ---------------------------------------------------------------------------

@dataclass
class DualChannelModelParams:
    """
    Physically grounded dual-channel receptor model connecting:
      - PPN density D_ppn (nematodes / 100g soil) -> ascr#18 concentration
      - Free-living density D_fl (nematodes / 100g soil) -> ascr#3 concentration
      - Competitive Hill activation on Channel A (N84V / upgraded) and Channel B (V368R / upgraded)
      - Betaxanthin CIE Lab delta_b* output (delta_b* = b*_channel - b*_blank)
    """
    b_max_A: float = 76.0   # Max delta_b* at saturation for Channel A (matches Beer-Lambert betaxanthin Lab b*)
    b_max_B: float = 76.0   # Max delta_b* at saturation for Channel B
    # Effective dissociation constants (in nematode-density equivalent units / 100g soil)
    # Channel A (N84V): prefers PPN (ascr#18) -> smaller Kd_A_ppn
    Kd_A_ppn: float = 45.0
    Kd_A_fl: float = 280.0
    # Channel B (V368R): prefers Free-Living (ascr#3) -> smaller Kd_B_fl
    Kd_B_ppn: float = 260.0
    Kd_B_fl: float = 55.0
    hill_n: float = 1.35
    # Economic management threshold (typical Meloidogyne incognita action threshold: 50 J2 / 100g soil)
    action_threshold: float = 50.0


def forward_dual_channel(
    d_ppn: np.ndarray | float,
    d_fl: np.ndarray | float,
    p: DualChannelModelParams = DualChannelModelParams(),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Competitive receptor occupancy model (explicitly models ascr#18 vs ascr#3 competition
    in the same GPR2 binding pocket, fixing simple additive approximations).
    Returns expected (delta_b_A, delta_b_B).
    """
    d_ppn = np.maximum(d_ppn, 0.0)
    d_fl = np.maximum(d_fl, 0.0)
    n = p.hill_n

    # Competitive Hill occupancy: ( (x/Kx)^n + (y/Ky)^n ) / (1 + (x/Kx)^n + (y/Ky)^n)
    act_A = (d_ppn / p.Kd_A_ppn) ** n + (d_fl / p.Kd_A_fl) ** n
    act_B = (d_ppn / p.Kd_B_ppn) ** n + (d_fl / p.Kd_B_fl) ** n

    delta_b_A = p.b_max_A * (act_A / (1.0 + act_A))
    delta_b_B = p.b_max_B * (act_B / (1.0 + act_B))
    return delta_b_A, delta_b_B


def invert_dual_channel_bayesian(
    obs_db_A: float,
    obs_db_B: float,
    sigma_b: float = 2.2,
    p: DualChannelModelParams = DualChannelModelParams(),
    grid_size: int = 160,
) -> dict:
    """
    Exact 2D grid Bayesian posterior inference over (D_ppn, D_fl) given noisy dual-channel
    CIE Lab delta_b* observations.
    Outputs posterior mean, median, 95% credible interval, P(D_ppn >= action_threshold),
    and 3-tier farm management decision.
    """
    ppn_grid = np.linspace(0.0, 220.0, grid_size)
    fl_grid = np.linspace(0.0, 260.0, grid_size)
    PPN, FL = np.meshgrid(ppn_grid, fl_grid, indexing="ij")

    pred_A, pred_B = forward_dual_channel(PPN, FL, p)

    # Gaussian likelihood on calibrated CIE Lab delta_b*
    log_lik = -0.5 * (((obs_db_A - pred_A) / sigma_b) ** 2 + ((obs_db_B - pred_B) / sigma_b) ** 2)
    # Weakly informative log-normal / exponential field prior (favors realistic soil densities)
    log_prior = -0.002 * PPN - 0.0015 * FL
    log_post = log_lik + log_prior
    log_post -= np.max(log_post)
    post = np.exp(log_post)
    post /= np.sum(post)

    # Marginalize over nuisance free-living nematode density D_fl
    marg_ppn = np.sum(post, axis=1)
    marg_fl = np.sum(post, axis=0)
    cdf_ppn = np.cumsum(marg_ppn)

    ppn_mean = float(np.sum(ppn_grid * marg_ppn))
    ppn_median = float(np.interp(0.50, cdf_ppn, ppn_grid))
    ppn_ci_lo = float(np.interp(0.025, cdf_ppn, ppn_grid))
    ppn_ci_hi = float(np.interp(0.975, cdf_ppn, ppn_grid))
    fl_mean = float(np.sum(fl_grid * marg_fl))

    prob_exceed = float(np.sum(marg_ppn[ppn_grid >= p.action_threshold]))

    if prob_exceed >= 0.75:
        tier = "HIGH_RISK"
        recommendation = "High Risk: Recommend Pre-Planting Nematicide / Biological Control"
    elif prob_exceed <= 0.25:
        tier = "LOW_RISK"
        recommendation = "Low Risk: Below Economic Threshold (No Treatment Needed)"
    else:
        tier = "BORDERLINE_RETEST"
        recommendation = "Borderline Uncertainty: Near Economic Threshold — Recommend 2nd Replicate / Multi-Point Resampling"

    return {
        "ppn_mean": ppn_mean,
        "ppn_median": ppn_median,
        "ppn_ci95": (ppn_ci_lo, ppn_ci_hi),
        "fl_mean": fl_mean,
        "prob_exceed_threshold": prob_exceed,
        "action_threshold": p.action_threshold,
        "decision_tier": tier,
        "recommendation": recommendation,
        "ppn_grid": ppn_grid,
        "marg_ppn": marg_ppn,
        "posterior_2d": post,
    }


# ---------------------------------------------------------------------------
# 5. End-to-End Analysis Entrypoint
# ---------------------------------------------------------------------------

def analyze_card_image(
    img_rgb: np.ndarray,
    params: DualChannelModelParams = DualChannelModelParams(),
) -> dict:
    """Run full pipeline on a raw camera photo (H,W,3 uint8/float)."""
    corners = detect_fiducials(img_rgb)
    deskewed = deskew_card(img_rgb, corners)
    M, patch_dE = fit_color_correction_matrix(deskewed)
    calibrated = apply_ccm_to_image(deskewed, M)

    raw_readouts = {}
    cal_readouts = {}
    for key, _, x1, y1, x2, y2 in STRIP_ROIS:
        r_raw = _sample_roi_trimmed_mean(deskewed, x1, y1, x2, y2, inset=0.24)
        r_cal = _sample_roi_trimmed_mean(calibrated, x1, y1, x2, y2, inset=0.24)
        raw_readouts[key] = {"rgb": r_raw, "lab": srgb255_to_lab(r_raw)}
        cal_readouts[key] = {"rgb": r_cal, "lab": srgb255_to_lab(r_cal)}

    # Subtract Blank reference strip to remove residual soil-extract tint
    db_A_cal = float(cal_readouts["Channel_3"]["lab"][2] - cal_readouts["Blank"]["lab"][2])
    db_B_cal = float(cal_readouts["Channel_18"]["lab"][2] - cal_readouts["Blank"]["lab"][2])

    db_A_raw = float(raw_readouts["Channel_3"]["lab"][2] - raw_readouts["Blank"]["lab"][2])
    db_B_raw = float(raw_readouts["Channel_18"]["lab"][2] - raw_readouts["Blank"]["lab"][2])

    # Adaptive measurement noise sigma scales with reference-patch calibration residual
    sigma_b = max(1.8, 0.85 * patch_dE + 1.2)
    bayesian = invert_dual_channel_bayesian(max(0.0, db_A_cal), max(0.0, db_B_cal), sigma_b=sigma_b, p=params)

    return {
        "corners": corners,
        "deskewed": deskewed,
        "calibrated": calibrated,
        "ccm": M,
        "patch_mean_dE": patch_dE,
        "patch_dE_breakdown": patch_delta_e_breakdown(deskewed, M),
        "raw_readouts": raw_readouts,
        "cal_readouts": cal_readouts,
        "delta_b_cal": (db_A_cal, db_B_cal),
        "delta_b_raw": (db_A_raw, db_B_raw),
        "sigma_b": sigma_b,
        "inference": bayesian,
    }


if __name__ == "__main__":
    # Quick self-test on a synthetic card
    from generate_card import generate_card_image, betaxanthin_level_to_srgb
    test_img = generate_card_image(
        strip_colors={
            "Channel_3": betaxanthin_level_to_srgb(0.62),
            "Channel_18": betaxanthin_level_to_srgb(0.24),
            "Blank": betaxanthin_level_to_srgb(0.02),
        },
        printable_blank=False,
    )
    res = analyze_card_image(np.asarray(test_img))
    inf = res["inference"]
    print(f"[Self-Test] Patch Calibration Residual dE = {res['patch_mean_dE']:.2f}")
    print(f"[Self-Test] Calibrated delta_b*: Ch-A={res['delta_b_cal'][0]:.2f}, Ch-B={res['delta_b_cal'][1]:.2f}")
    print(f"[Self-Test] PPN Estimate: {inf['ppn_mean']:.1f} / 100g soil (95% CI: {inf['ppn_ci95'][0]:.1f} - {inf['ppn_ci95'][1]:.1f})")
    print(f"[Self-Test] P(Exceed Threshold 50) = {inf['prob_exceed_threshold']*100:.1f}% -> {inf['decision_tier']}")
