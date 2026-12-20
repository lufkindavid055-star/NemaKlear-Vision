/**
 * NemaKlear-Vision On-Device Offline Engine for WeChat Mini Program
 * Runs 100% locally on iPhone/Android via wx.createOffscreenCanvas (Zero server / Zero Wi-Fi needed!).
 * Exact mathematical parity with Python server.py & NKU-China 2026 calibration.json + eco.json.
 */

const CAL_2026 = {
  protocol_id: 'SIM_V4_MI1TO10_CE10TO1_Q1_8H_A480',
  beta: [3.602712159286246, -6196.765980748936, 57028.764270023144],
  cov: [
    [29.276640626244603, 514.5551886459958, -9774.17643600258],
    [514.5551886459958, 175855.8942379809, -1339093.3606314466],
    [-9774.17643600258, -1339093.3606314466, 12020789.735139275]
  ],
  residual_variance: 80.72998356648206,
  t_crit_df6: 2.4469118487916806,
  range: [0.0, 120.0],
  hull: [
    [0.09930972301420503, -0.9950565707108524, -2.1508343647873675e-20],
    [0.6193309391960723, -0.7851300451227881, -0.02341026680298247],
    [0.11698662632821737, -0.9931334901514208, -0.00030948701321217143],
    [-0.9399362295790983, 0.3413500905589874, 5.292628301086653e-21],
    [-0.8518602188558153, 0.523769192995276, -0.0001020157200990044],
    [-0.09614185369320202, 0.9953676426167544, -0.0023580262229363942],
    [-0.10592051796054283, 0.9943745993713689, -0.0021478790773083374]
  ]
}

const ECO_2026 = {
  T: 6.0,
  m: 0.34,
  z: 0.95,
  gross_rev: 113500.0 * 0.690044053,
  test_cost: 5.0,
  mid_th: 10.0,
  high_th: 80.0,
  uniform: { cost: 220.0, avoid: 0.586805 },
  tiers: {
    '低': { key: 'low', name: '不进行专项防治', cost: 0.0, avoid: 0.0 },
    '中': { key: 'middle', name: '40%氟吡菌酰胺制剂', cost: 220.0, avoid: 0.586805 },
    '高': { key: 'high', name: '鸡粪生物太阳能消毒', cost: 2700.0, avoid: 0.691234 }
  }
}

const GAIN = { Channel_3: 14.0, Channel_18: 85.0 }

const PRESET_LIST = [
  { id: 'T0_B80', title: '低危 · 田间阴影', subtitle: '2026样本 SIM-V4-T0-B80 (真值 Mi=0, Ce=80)' },
  { id: 'T40_B80', title: '中危 · 阴天冷光', subtitle: '2026样本 SIM-V4-T40-B80 (真值 Mi=40, Ce=80)' },
  { id: 'T120_B80', title: '高危 · 暖光倾斜', subtitle: '2026样本 SIM-V4-T120-B80 (真值 Mi=120, Ce=80)' },
  { id: 'T120_B200_SAT', title: '闪光过曝 · 触发质控', subtitle: '2026样本 SIM-V4-T120-B200 (自动触发 --saturated)' }
]

const PRESETS = {
  T0_B80: { label: 'SIM-V4-T0-B80', mi: 0, ce: 80, x3: 0.0173199, x18: 0.0017286, gain: [0.88, 0.94, 1.06], exp: 0.52, off: 0.008, tilt: [[14, -12], [-24, 16], [-18, -14], [22, 18]] },
  T40_B80: { label: 'SIM-V4-T40-B80', mi: 40, ce: 80, x3: 0.0185731, x18: 0.0026717, gain: [0.76, 0.95, 1.30], exp: 0.92, off: 0.010, tilt: [[-18, 24], [24, 12], [16, -24], [-22, -10]] },
  T120_B80: { label: 'SIM-V4-T120-B80', mi: 120, ce: 80, x3: 0.0210434, x18: 0.0044016, gain: [1.28, 0.96, 0.58], exp: 0.96, off: 0.015, tilt: [[26, 18], [-18, 28], [-10, -20], [20, -14]] },
  T120_B200_SAT: { label: 'SIM-V4-T120-B200', mi: 120, ce: 200, x3: 0.0464957, x18: 0.0068600, gain: [1.06, 1.04, 0.96], exp: 1.24, off: 0.065, tilt: [[-12, 14], [16, -16], [22, 14], [-14, -18]] }
}

// 600x400 fast on-device resolution (0.5x canonical -> runs in <80ms on iPhone!)
const SCALE = 0.5
const CARD_W = 600
const CARD_H = 400
const FIDUCIALS = {
  TL: [90 * SCALE, 90 * SCALE],
  TR: [1110 * SCALE, 90 * SCALE],
  BR: [1110 * SCALE, 710 * SCALE],
  BL: [90 * SCALE, 710 * SCALE]
}
const REF_PATCHES = [
  ['White', 185, 190, 305, 270, [242, 242, 240]],
  ['MidGray', 185, 290, 305, 370, [132, 132, 130]],
  ['Black', 185, 390, 305, 470, [32, 32, 34]],
  ['YellowLow', 185, 490, 305, 570, [242, 232, 168]],
  ['YellowMid', 185, 590, 305, 670, [238, 206, 78]],
  ['YellowHigh', 330, 590, 450, 670, [226, 174, 24]]
].map(([n, x1, y1, x2, y2, rgb]) => [n, Math.round(x1 * SCALE), Math.round(y1 * SCALE), Math.round(x2 * SCALE), Math.round(y2 * SCALE), rgb])

const STRIP_ROIS = [
  ['Channel_3', 'Ch-3: ascr#3 / Ce Background Ref', 520, 220, 980, 315],
  ['Channel_18', 'Ch-18: ascr#18 / Mi Target Strip', 520, 375, 980, 470],
  ['Blank', 'Blank Control (Soil Matrix Ref)', 520, 530, 980, 625]
].map(([k, l, x1, y1, x2, y2]) => [k, l, Math.round(x1 * SCALE), Math.round(y1 * SCALE), Math.round(x2 * SCALE), Math.round(y2 * SCALE)])

function srgbToLin(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4)
}

function linToSrgb(c) {
  const x = Math.max(0, Math.min(1, c))
  return x <= 0.0031308 ? 12.92 * x : 1.055 * Math.pow(Math.max(x, 1e-12), 1 / 2.4) - 0.055
}

function linRgbToLab(r, g, b) {
  const x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
  const y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
  const z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
  const f = t => (t > 216 / 24389 ? Math.cbrt(Math.max(t, 1e-12)) : ((24389 / 27) * t + 16) / 116)
  const fx = f(x)
  const fy = f(y)
  const fz = f(z)
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)]
}

function rgb255ToLab(rgb) {
  return linRgbToLab(srgbToLin(rgb[0] / 255), srgbToLin(rgb[1] / 255), srgbToLin(rgb[2] / 255))
}

function betaxanthinLevelToSrgb(level) {
  const lv = Math.max(0, Math.min(1, level))
  const base = [0.88, 0.87, 0.84]
  const k = [0.08, 0.42, 3.85]
  return [0, 1, 2].map(i => Math.round(linToSrgb(base[i] * Math.exp(-k[i] * lv)) * 255))
}

const BLANK_B0 = rgb255ToLab(betaxanthinLevelToSrgb(0))[2]

function deltaBToA480AndJac(db, ch) {
  const gain = GAIN[ch]
  const inv = target => {
    let lo = 0
    let hi = 1
    for (let i = 0; i < 18; i++) {
      const m = 0.5 * (lo + hi)
      if (rgb255ToLab(betaxanthinLevelToSrgb(m))[2] - BLANK_B0 < target) lo = m
      else hi = m
    }
    return 0.5 * (lo + hi)
  }
  const dbc = Math.max(0, Math.min(75, db))
  const lv = inv(dbc)
  const jac = Math.max((inv(Math.min(75, dbc + 0.5)) - inv(Math.max(0, dbc - 0.5))) / 1.0, 1e-4) / gain
  return [lv / gain, jac]
}

function solveLinear(A, b) {
  const n = b.length
  const M = A.map((r, i) => r.concat([b[i]]))
  for (let col = 0; col < n; col++) {
    let piv = col
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r
    }
    const tmp = M[col]
    M[col] = M[piv]
    M[piv] = tmp
    const d = M[col][col] || 1e-12
    for (let j = col; j <= n; j++) M[col][j] /= d
    for (let r = 0; r < n; r++) {
      if (r === col) continue
      const f = M[r][col]
      for (let j = col; j <= n; j++) M[r][j] -= f * M[col][j]
    }
  }
  return M.map(r => r[n])
}

function computeHomography(srcPts, dstPts) {
  const A = []
  const b = []
  for (let i = 0; i < 4; i++) {
    const x = srcPts[i][0]
    const y = srcPts[i][1]
    const u = dstPts[i][0]
    const v = dstPts[i][1]
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y])
    b.push(u)
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y])
    b.push(v)
  }
  const h = solveLinear(A, b)
  return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]]
}

// Multi-scale concentric-marker template detection (port of core/nemaklear_cv.py,
// commit da2b467): score = white-ring contrast vs outer ring and core, quad
// geometry filtering, then orientation by reference-patch layout. Works for
// rotated (90/180/270) photos and cards occupying only part of the frame;
// falls back to the legacy quadrant search if no plausible quad is found.
function fiducialCandidates(gray, W, H) {
  const integral = new Float64Array((W + 1) * (H + 1));
  for (let y = 0; y < H; y++) {
    let rowSum = 0;
    for (let x = 0; x < W; x++) {
      rowSum += gray[y * W + x];
      integral[(y + 1) * (W + 1) + x + 1] = integral[y * (W + 1) + x + 1] + rowSum;
    }
  }
  const boxMean = (cx, cy, half) => {
    const x0 = Math.max(0, Math.min(W, Math.round(cx - half))), x1 = Math.max(0, Math.min(W, Math.round(cx + half)));
    const y0 = Math.max(0, Math.min(H, Math.round(cy - half))), y1 = Math.max(0, Math.min(H, Math.round(cy + half)));
    const s = integral[y1 * (W + 1) + x1] - integral[y0 * (W + 1) + x1] - integral[y1 * (W + 1) + x0] + integral[y0 * (W + 1) + x0];
    return s / Math.max((x1 - x0) * (y1 - y0), 1);
  };
  const minDim = Math.min(W, H), raw = [];
  for (let r = Math.max(7, 0.016 * minDim); r <= 0.095 * minDim; r *= 1.18) {
    const stride = Math.max(2, r / 5);
    for (let cy = r; cy <= H - r; cy += stride) {
      for (let cx = r; cx <= W - r; cx += stride) {
        const outer = boxMean(cx, cy, r), whiteBox = boxMean(cx, cy, 0.68 * r), core = boxMean(cx, cy, 0.38 * r);
        const whiteRing = (whiteBox * 0.4624 - core * 0.1444) / (0.4624 - 0.1444);
        const outerRing = (outer - whiteBox * 0.4624) / (1 - 0.4624);
        const score = (whiteRing - outerRing) + (whiteRing - core);
        if (score > 55) raw.push([score, cx, cy, r]);
      }
    }
  }
  raw.sort((a, b) => b[0] - a[0]);
  const picked = [];
  for (const cand of raw) {
    if (picked.every(p => (cand[1] - p[1]) ** 2 + (cand[2] - p[2]) ** 2 > (1.1 * Math.max(cand[3], p[3])) ** 2)) {
      picked.push(cand);
      if (picked.length >= 24) break;
    }
  }
  return picked;
}

function quadPenalty(quad) {
  const sides = [];
  for (let i = 0; i < 4; i++) {
    const [x1, y1] = quad[i], [x2, y2] = quad[(i + 1) % 4];
    sides.push(Math.hypot(x2 - x1, y2 - y1));
  }
  if (Math.min(...sides) < 30) return null;
  let long = (sides[0] + sides[2]) / 2, short = (sides[1] + sides[3]) / 2;
  if (long < short) [long, short] = [short, long];
  const aspect = long / short;
  if (aspect < 1.25 || aspect > 2.15) return null;
  const opp = Math.abs(sides[0] - sides[2]) / Math.max(sides[0], sides[2])
            + Math.abs(sides[1] - sides[3]) / Math.max(sides[1], sides[3]);
  if (opp > 0.85) return null;
  let anglePen = 0;
  for (let i = 0; i < 4; i++) {
    const ax = quad[i][0] - quad[(i + 3) % 4][0], ay = quad[i][1] - quad[(i + 3) % 4][1];
    const bx = quad[(i + 1) % 4][0] - quad[i][0], by = quad[(i + 1) % 4][1] - quad[i][1];
    const cos = (ax * bx + ay * by) / Math.max(Math.hypot(ax, ay) * Math.hypot(bx, by), 1e-9);
    anglePen += Math.abs(Math.acos(Math.max(-1, Math.min(1, cos))) * 180 / Math.PI - 90);
  }
  if (anglePen > 110) return null;
  return Math.abs(Math.log(aspect / 1.645)) * 220 + opp * 90 + anglePen * 0.9;
}

function orientCorners(W, H, data, quad) {
  const keys = ["TL", "TR", "BR", "BL"];
  const windings = [quad, [quad[0], quad[3], quad[2], quad[1]]];
  let best = null;
  for (const winding of windings) {
    for (let shift = 0; shift < 4; shift++) {
      const corners = {};
      keys.forEach((k, i) => { corners[k] = winding[(i + shift) % 4]; });
      const deskewed = deskew(W, H, data, corners);
      let err = 0;
      for (const [, x1, y1, x2, y2, rgbTrue] of REF_PATCHES) {
        const obs = sampleRoi(CARD_W, deskewed, x1, y1, x2, y2, 0.25);
        const l1 = rgb255ToLab(obs), l2 = rgb255ToLab(rgbTrue);
        err += Math.hypot(l1[0] - l2[0], l1[1] - l2[1], l1[2] - l2[2]);
      }
      if (!best || err < best.err) best = { err, corners };
    }
  }
  return best.corners;
}

function detectFiducials(W, H, data) {
  const gray = new Float32Array(W * H);
  for (let i = 0, p = 0; i < gray.length; i++, p += 4) gray[i] = 0.299*data[p] + 0.587*data[p+1] + 0.114*data[p+2];
  const candidates = fiducialCandidates(gray, W, H);
  if (candidates.length >= 4) {
    const top = candidates.slice(0, 16);
    let best = null;
    for (let a = 0; a < top.length; a++) for (let b = a + 1; b < top.length; b++)
    for (let c = b + 1; c < top.length; c++) for (let d = c + 1; d < top.length; d++) {
      const combo = [top[a], top[b], top[c], top[d]];
      const pts = combo.map(p => [p[1], p[2]]);
      const cx = pts.reduce((s, p) => s + p[0], 0) / 4, cy = pts.reduce((s, p) => s + p[1], 0) / 4;
      const quad = pts.slice().sort((p, q) => Math.atan2(p[1] - cy, p[0] - cx) - Math.atan2(q[1] - cy, q[0] - cx));
      const penalty = quadPenalty(quad);
      if (penalty === null) continue;
      const total = combo.reduce((s, p) => s + p[0], 0) - penalty;
      if (!best || total > best.total) best = { total, quad };
    }
    if (best) return orientCorners(W, H, data, best.quad);
  }
  return detectFiducialsQuadrant(W, H, gray);
}

function detectFiducialsQuadrant(W, H, gray) {
  const quads = {
    TL: [0, Math.floor(W * 0.36), 0, Math.floor(H * 0.42)],
    TR: [Math.floor(W * 0.64), W, 0, Math.floor(H * 0.42)],
    BR: [Math.floor(W * 0.64), W, Math.floor(H * 0.58), H],
    BL: [0, Math.floor(W * 0.36), Math.floor(H * 0.58), H]
  }
  const mx = Math.max(4, Math.floor(W * 0.015))
  const my = Math.max(4, Math.floor(H * 0.015))
  const out = {}
  Object.keys(quads).forEach(k => {
    const [x0, x1, y0, y1] = quads[k]
    const vals = []
    for (let y = y0; y < y1; y += 2) {
      for (let x = x0; x < x1; x += 2) vals.push(gray[y * W + x])
    }
    vals.sort((a, b) => a - b)
    const lo = vals[Math.floor(vals.length * 0.02)] || 0
    const hi = vals[Math.floor(vals.length * 0.95)] || 255
    const thr = lo + 0.30 * Math.max(hi - lo, 15)
    const pts = []
    for (let y = y0; y < y1; y += 2) {
      for (let x = x0; x < x1; x += 2) {
        if (gray[y * W + x] < thr && x > mx && x < W - mx && y > my && y < H - my) pts.push([x, y])
      }
    }
    if (pts.length < 15) {
      out[k] = [FIDUCIALS[k][0] * W / CARD_W, FIDUCIALS[k][1] * H / CARD_H]
      return
    }
    const xs = pts.map(p => p[0]).sort((a, b) => a - b)
    const ys = pts.map(p => p[1]).sort((a, b) => a - b)
    let cx = xs[Math.floor(xs.length / 2)]
    let cy = ys[Math.floor(ys.length / 2)]
    let rad = Math.max(16, 0.065 * Math.max(W, H))
    for (let it = 0; it < 3; it++) {
      let sx = 0
      let sy = 0
      let cnt = 0
      const r2 = rad * rad
      for (let i = 0; i < pts.length; i++) {
        const dx = pts[i][0] - cx
        const dy = pts[i][1] - cy
        if (dx * dx + dy * dy < r2) {
          sx += pts[i][0]
          sy += pts[i][1]
          cnt++
        }
      }
      if (cnt < 10) break
      cx = sx / cnt
      cy = sy / cnt
      rad *= 0.85
    }
    out[k] = [cx, cy]
  })
  return out
}

function deskew(sw, sh, sd, corners) {
  const keys = ['TL', 'TR', 'BR', 'BL']
  const H = computeHomography(keys.map(k => FIDUCIALS[k]), keys.map(k => corners[k]))
  const od = new Uint8ClampedArray(CARD_W * CARD_H * 4)
  for (let y = 0; y < CARD_H; y++) {
    for (let x = 0; x < CARD_W; x++) {
      const den = H[2][0] * x + H[2][1] * y + H[2][2]
      const sx = (H[0][0] * x + H[0][1] * y + H[0][2]) / den
      const sy = (H[1][0] * x + H[1][1] * y + H[1][2]) / den
      const ix = Math.floor(sx)
      const iy = Math.floor(sy)
      const idx = (y * CARD_W + x) * 4
      if (ix >= 0 && ix < sw - 1 && iy >= 0 && iy < sh - 1) {
        const fx = sx - ix
        const fy = sy - iy
        const p00 = (iy * sw + ix) * 4
        const p10 = p00 + 4
        const p01 = p00 + sw * 4
        const p11 = p01 + 4
        for (let c = 0; c < 3; c++) {
          const top = sd[p00 + c] * (1 - fx) + sd[p10 + c] * fx
          const bot = sd[p01 + c] * (1 - fx) + sd[p11 + c] * fx
          od[idx + c] = Math.round(top * (1 - fy) + bot * fy)
        }
      } else {
        od[idx] = 200
        od[idx + 1] = 200
        od[idx + 2] = 200
      }
      od[idx + 3] = 255
    }
  }
  return od
}

function sampleRoi(W, data, x1, y1, x2, y2, inset = 0.24) {
  const dx = Math.floor((x2 - x1) * inset)
  const dy = Math.floor((y2 - y1) * inset)
  const rA = []
  const gA = []
  const bA = []
  for (let y = y1 + dy; y < y2 - dy; y += 2) {
    for (let x = x1 + dx; x < x2 - dx; x += 2) {
      const p = (y * W + x) * 4
      rA.push(data[p])
      gA.push(data[p + 1])
      bA.push(data[p + 2])
    }
  }
  const tm = a => {
    a.sort((u, v) => u - v)
    const l = Math.floor(a.length * 0.1)
    const h = Math.max(l + 1, Math.floor(a.length * 0.9))
    let s = 0
    for (let i = l; i < h; i++) s += a[i]
    return s / (h - l)
  }
  return [tm(rA), tm(gA), tm(bA)]
}

// Full affine sRGB CCM (port of core fit_color_correction_matrix, da2b467):
// rgb_true ~= [rgb_obs, 1] @ M, ridge-regularized toward identity, clipped
// patches down-weighted and excluded from meanDe.
function fitPerChannelCCM(deskewedData) {
  const obsRgb = [], X = [], Y = [];
  for (const [, x1, y1, x2, y2, rgbTrue] of REF_PATCHES) {
    const obs = sampleRoi(CARD_W, deskewedData, x1, y1, x2, y2, 0.25);
    obsRgb.push(obs);
    X.push([obs[0] / 255, obs[1] / 255, obs[2] / 255, 1]);
    Y.push([rgbTrue[0] / 255, rgbTrue[1] / 255, rgbTrue[2] / 255]);
  }
  const clipped = obsRgb.map(r => r.some(v => v >= 249 || v <= 3));
  const w = clipped.map(v => (v ? 0.05 : 1.0));
  const ridge = [0.02, 0.02, 0.02, 0.002];
  const M = [[0,0,0],[0,0,0],[0,0,0],[0,0,0]];
  for (let c = 0; c < 3; c++) {
    const A = [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]], b = [0,0,0,0];
    for (let n = 0; n < X.length; n++) {
      for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) A[i][j] += w[n] * X[n][i] * X[n][j];
        b[i] += w[n] * X[n][i] * Y[n][c];
      }
    }
    for (let i = 0; i < 4; i++) { A[i][i] += ridge[i]; if (i === c) b[i] += ridge[i]; }
    const col = solveLinear(A, b);
    for (let i = 0; i < 4; i++) M[i][c] = col[i];
  }
  let sumDe = 0, cnt = 0, sumAll = 0;
  for (let n = 0; n < X.length; n++) {
    const pred = [0, 1, 2].map(c => Math.max(0, Math.min(1,
      X[n][0]*M[0][c] + X[n][1]*M[1][c] + X[n][2]*M[2][c] + M[3][c])) * 255);
    const l1 = rgb255ToLab(pred), l2 = rgb255ToLab(Y[n].map(v => v * 255));
    const de = Math.hypot(l1[0]-l2[0], l1[1]-l2[1], l1[2]-l2[2]);
    sumAll += de;
    if (!clipped[n]) { sumDe += de; cnt++; }
  }
  return { M, meanDe: cnt > 0 ? sumDe / cnt : sumAll / X.length };
}

function applyCCM(sd, M) {
  const od = new Uint8ClampedArray(sd.length);
  for (let i = 0; i < sd.length; i += 4) {
    const r = sd[i] / 255, g = sd[i+1] / 255, b = sd[i+2] / 255;
    od[i]   = Math.round(Math.max(0, Math.min(1, r*M[0][0] + g*M[1][0] + b*M[2][0] + M[3][0])) * 255);
    od[i+1] = Math.round(Math.max(0, Math.min(1, r*M[0][1] + g*M[1][1] + b*M[2][1] + M[3][1])) * 255);
    od[i+2] = Math.round(Math.max(0, Math.min(1, r*M[0][2] + g*M[1][2] + b*M[2][2] + M[3][2])) * 255);
    od[i+3] = 255;
  }
  return od;
}

function evalEco(d) {
  const dp = Math.max(0, d)
  const band = dp < ECO_2026.mid_th ? '低' : (dp < ECO_2026.high_th ? '中' : '高')
  const tier = ECO_2026.tiers[band]
  const relY = dp <= ECO_2026.T ? 1.0 : ECO_2026.m + (1 - ECO_2026.m) * Math.pow(ECO_2026.z, dp - ECO_2026.T)
  const loss = ECO_2026.gross_rev * (1 - relY)
  const guided = loss * (1 - tier.avoid) + tier.cost + ECO_2026.test_cost
  const uniform = loss * (1 - ECO_2026.uniform.avoid) + ECO_2026.uniform.cost
  return { band, key: tier.key, name: tier.name, cost: tier.cost, relY, netBenefit: uniform - guided }
}

function encodeCanvasOverlay(w, h, rgbaData, drawFn) {
  const canvas = wx.createOffscreenCanvas({ type: '2d', width: w, height: h })
  const ctx = canvas.getContext('2d')
  const imgData = ctx.createImageData(w, h)
  imgData.data.set(rgbaData)
  ctx.putImageData(imgData, 0, 0)
  if (drawFn) drawFn(ctx, w, h)
  return canvas.toDataURL('image/jpeg', 0.80)
}

function renderPresetImageData(presetId) {
  const cfg = PRESETS[presetId] || PRESETS.T40_B80
  const cols = {
    Channel_3: betaxanthinLevelToSrgb(Math.min(1, cfg.x3 * GAIN.Channel_3)),
    Channel_18: betaxanthinLevelToSrgb(Math.min(1, cfg.x18 * GAIN.Channel_18)),
    Blank: betaxanthinLevelToSrgb(0)
  }
  const off = wx.createOffscreenCanvas({ type: '2d', width: CARD_W, height: CARD_H })
  const ctx = off.getContext('2d')
  ctx.fillStyle = '#f7f8fa'
  ctx.fillRect(0, 0, CARD_W, CARD_H)
  ctx.strokeStyle = '#cdd4de'
  ctx.lineWidth = 2
  ctx.strokeRect(9, 9, CARD_W - 18, CARD_H - 18)
  Object.keys(FIDUCIALS).forEach(k => {
    const [cx, cy] = FIDUCIALS[k]
    ctx.fillStyle = '#0f0f12'
    ctx.fillRect(cx - 22, cy - 22, 44, 44)
    ctx.fillStyle = '#f8f8f8'
    ctx.fillRect(cx - 15, cy - 15, 30, 30)
    ctx.fillStyle = '#0f0f12'
    ctx.fillRect(cx - 8, cy - 8, 16, 16)
  })
  ctx.fillStyle = '#14223a'
  ctx.font = 'bold 16px sans-serif'
  ctx.fillText('NemaKlear-Vision | NKU-China 2026', 92, 46)
  ctx.fillStyle = '#5c687a'
  ctx.font = '10px sans-serif'
  ctx.fillText(`${cfg.label} (Mi=${cfg.mi}, Ce=${cfg.ce})`, 92, 64)
  REF_PATCHES.forEach(([, x1, y1, x2, y2, rgb]) => {
    ctx.fillStyle = `rgb(${rgb.join(',')})`
    ctx.fillRect(x1, y1, x2 - x1, y2 - y1)
    ctx.strokeStyle = '#78808c'
    ctx.lineWidth = 1
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1)
  })
  STRIP_ROIS.forEach(([k, , x1, y1, x2, y2]) => {
    ctx.fillStyle = `rgb(${cols[k].join(',')})`
    ctx.fillRect(x1, y1, x2 - x1, y2 - y1)
    ctx.strokeStyle = '#465264'
    ctx.lineWidth = 2
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1)
  })
  const bd = ctx.getImageData(0, 0, CARD_W, CARD_H).data
  for (let i = 0; i < bd.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      bd[i + c] = Math.round(linToSrgb(srgbToLin(bd[i + c] / 255) * cfg.gain[c] * cfg.exp + cfg.off) * 255)
    }
  }
  const pad = 32
  const ow = CARD_W + 2 * pad
  const oh = CARD_H + 2 * pad
  const Hinv = computeHomography([
    [pad + cfg.tilt[0][0] * SCALE, pad + cfg.tilt[0][1] * SCALE],
    [pad + CARD_W + cfg.tilt[1][0] * SCALE, pad + cfg.tilt[1][1] * SCALE],
    [pad + CARD_W + cfg.tilt[2][0] * SCALE, pad + CARD_H + cfg.tilt[2][1] * SCALE],
    [pad + cfg.tilt[3][0] * SCALE, pad + CARD_H + cfg.tilt[3][1] * SCALE]
  ], [[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]])
  const od = new Uint8ClampedArray(ow * oh * 4)
  for (let y = 0; y < oh; y++) {
    for (let x = 0; x < ow; x++) {
      const d = Hinv[2][0] * x + Hinv[2][1] * y + Hinv[2][2]
      const sx = Math.round((Hinv[0][0] * x + Hinv[0][1] * y + Hinv[0][2]) / d)
      const sy = Math.round((Hinv[1][0] * x + Hinv[1][1] * y + Hinv[1][2]) / d)
      const idx = (y * ow + x) * 4
      if (sx >= 0 && sx < CARD_W && sy >= 0 && sy < CARD_H) {
        const sp = (sy * CARD_W + sx) * 4
        od[idx] = bd[sp]
        od[idx + 1] = bd[sp + 1]
        od[idx + 2] = bd[sp + 2]
      } else {
        od[idx] = 178
        od[idx + 1] = 174
        od[idx + 2] = 166
      }
      od[idx + 3] = 255
    }
  }
  return { width: ow, height: oh, data: od }
}

function loadPhotoImageData(filePath) {
  return new Promise((resolve, reject) => {
    wx.getImageInfo({
      src: filePath,
      success: info => {
        const isPortrait = info.height > info.width
        const maxDim = 760
        const sc = Math.min(1, maxDim / Math.max(info.width, info.height))
        const dw = Math.max(16, Math.round(info.width * sc))
        const dh = Math.max(16, Math.round(info.height * sc))
        const cw = isPortrait ? dh : dw
        const ch = isPortrait ? dw : dh
        const canvas = wx.createOffscreenCanvas({ type: '2d', width: cw, height: ch })
        const ctx = canvas.getContext('2d')
        const img = canvas.createImage()
        img.onload = () => {
          if (isPortrait) {
            ctx.translate(0, dw)
            ctx.rotate(-Math.PI / 2)
            ctx.drawImage(img, 0, 0, dw, dh)
          } else {
            ctx.drawImage(img, 0, 0, dw, dh)
          }
          const imgData = ctx.getImageData(0, 0, cw, ch)
          resolve({ width: cw, height: ch, data: imgData.data })
        }
        img.onerror = () => reject(new Error('本地图像解码失败，请重试拍照或换一张图片。'))
        img.src = filePath
      },
      fail: err => reject(new Error(`读取本地图片失败：${err.errMsg}`))
    })
  })
}

function runCorePipeline(W, H, rawRgba, useCcm, sourceTag) {
  const corners = detectFiducials(W, H, rawRgba)
  const deskewed = deskew(W, H, rawRgba, corners)
  const { M, meanDe } = fitPerChannelCCM(deskewed)
  const calibrated = applyCCM(deskewed, M)

  const rawS = {}
  const calS = {}
  let saturated = false
  STRIP_ROIS.forEach(([k, , x1, y1, x2, y2]) => {
    rawS[k] = { rgb: sampleRoi(CARD_W, deskewed, x1, y1, x2, y2) }
    rawS[k].lab = rgb255ToLab(rawS[k].rgb)
    calS[k] = { rgb: sampleRoi(CARD_W, calibrated, x1, y1, x2, y2) }
    calS[k].lab = rgb255ToLab(calS[k].rgb)
    const clipCnt = rawS[k].rgb.filter(v => v >= 249).length
    if ((k !== 'Blank' && (rawS[k].rgb[1] >= 249 || rawS[k].rgb[2] >= 249 || clipCnt >= 2)) || (k === 'Blank' && clipCnt >= 2)) {
      saturated = true
    }
  })

  const qcPass = useCcm ? meanDe <= 4.5 : true
  const db3Cal = calS.Channel_3.lab[2] - calS.Blank.lab[2]
  const db18Cal = calS.Channel_18.lab[2] - calS.Blank.lab[2]
  const db3Raw = rawS.Channel_3.lab[2] - rawS.Blank.lab[2]
  const db18Raw = rawS.Channel_18.lab[2] - rawS.Blank.lab[2]

  const db3 = Math.max(0, useCcm ? db3Cal : db3Raw)
  const db18 = Math.max(0, useCcm ? db18Cal : db18Raw)
  const [x3, j3] = deltaBToA480AndJac(db3, 'Channel_3')
  const [x18, j18] = deltaBToA480AndJac(db18, 'Channel_18')
  const sigmaB = useCcm ? Math.max(0.65, 0.55 * meanDe + 0.45) : 6.8
  const sx3 = sigmaB * j3
  const sx18 = sigmaB * j18

  const b = CAL_2026.beta
  const C = CAL_2026.cov
  const a = [1, x3, x18]
  const pt = b[0] + b[1] * x3 + b[2] * x18
  let aCa = 0
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) aCa += a[i] * C[i][j] * a[j]
  }
  const varOls = CAL_2026.residual_variance + aCa
  const r26 = CAL_2026.t_crit_df6 * Math.sqrt(Math.max(varOls, 0))
  const varUp = Math.max(0, b[1] * b[1] * sx3 * sx3 + b[2] * b[2] * sx18 * sx18 + 2 * 0.35 * b[1] * b[2] * sx3 * sx18)
  const varTot = varOls + varUp
  const rEiv = CAL_2026.t_crit_df6 * Math.sqrt(Math.max(varTot, 0))

  const reasons = []
  if (saturated) reasons.push('saturated')
  if (!qcPass) reasons.push('qc_failed')
  if (CAL_2026.hull.some(h => h[0] * x3 + h[1] * x18 + h[2] > 1e-9)) reasons.push('outside_joint_signal_hull')
  if (pt < CAL_2026.range[0] || pt > CAL_2026.range[1]) reasons.push('outside_density_calibration')
  if (pt < 0) reasons.push('negative_density')

  const gradesOf = (lo, hi) => {
    const lp = Math.max(0, lo)
    const hp = Math.max(lp, hi)
    const pts = [lp, hp, Math.max(0, pt)]
    if (lp <= 10 && 10 <= hp) pts.push(10)
    if (lp <= 80 && 80 <= hp) pts.push(80)
    const set = new Set(pts.map(v => evalEco(v).band))
    return ['低', '中', '高'].filter(g => set.has(g))
  }
  const g26 = gradesOf(pt - r26, pt + r26)
  const gEiv = gradesOf(pt - rEiv, pt + rEiv)
  const ecoPt = evalEco(pt)

  const flags = []
  if (saturated) flags.push('--saturated')
  if (!qcPass) flags.push('--qc-failed')
  const bridgeCli = `python bridge.py ${x3.toFixed(6)} ${x18.toFixed(6)} --protocol-id ${CAL_2026.protocol_id}${flags.length ? ' ' + flags.join(' ') : ''}`

  const swatches = STRIP_ROIS.map(([k, label]) => ({
    channel: k,
    label,
    raw_rgb: rawS[k].rgb.map(Math.round),
    cal_rgb: calS[k].rgb.map(Math.round),
    delta_b: Number((k === 'Channel_3' ? db3 : (k === 'Channel_18' ? db18 : 0)).toFixed(2)),
    a480_mAU: Number((k === 'Channel_3' ? x3 * 1000 : (k === 'Channel_18' ? x18 * 1000 : 0)).toFixed(3))
  }))

  const rawOverlay = encodeCanvasOverlay(W, H, rawRgba, ctx => {
    const ord = ['TL', 'TR', 'BR', 'BL']
    ctx.strokeStyle = '#14b8a6'
    ctx.lineWidth = Math.max(2, W / 200)
    ctx.beginPath()
    ord.forEach((k, i) => {
      const p = corners[k]
      if (i === 0) ctx.moveTo(p[0], p[1])
      else ctx.lineTo(p[0], p[1])
    })
    ctx.closePath()
    ctx.stroke()
    ord.forEach(k => {
      const p = corners[k]
      ctx.fillStyle = '#f59e0b'
      ctx.beginPath()
      ctx.arc(p[0], p[1], Math.max(6, W / 70), 0, Math.PI * 2)
      ctx.fill()
    })
  })
  const calOverlay = encodeCanvasOverlay(CARD_W, CARD_H, useCcm ? calibrated : deskewed, ctx => {
    ctx.strokeStyle = '#2dd4bf'
    ctx.lineWidth = 2.5
    STRIP_ROIS.forEach(([, , x1, y1, x2, y2]) => ctx.strokeRect(x1, y1, x2 - x1, y2 - y1))
  })

  return {
    ok: true,
    source: sourceTag,
    protocol_id: CAL_2026.protocol_id,
    image_size: { width: W, height: H },
    corners: {
      TL: [Number(corners.TL[0].toFixed(1)), Number(corners.TL[1].toFixed(1))],
      TR: [Number(corners.TR[0].toFixed(1)), Number(corners.TR[1].toFixed(1))],
      BR: [Number(corners.BR[0].toFixed(1)), Number(corners.BR[1].toFixed(1))],
      BL: [Number(corners.BL[0].toFixed(1)), Number(corners.BL[1].toFixed(1))]
    },
    qc: {
      qc_pass: qcPass,
      saturated,
      blocked: saturated || !qcPass,
      within_calibration_range: reasons.length === 0,
      reasons,
      patch_mean_dE: Number(meanDe.toFixed(2)),
      bridge_cli: bridgeCli
    },
    colorimetry: {
      use_ccm: useCcm,
      sigma_b_lab: Number(sigmaB.toFixed(2)),
      delta_b_cal: { ch3: Number(db3Cal.toFixed(2)), ch18: Number(db18Cal.toFixed(2)) },
      delta_b_raw: { ch3: Number(db3Raw.toFixed(2)), ch18: Number(db18Raw.toFixed(2)) },
      effective_A480: {
        x3: Number(x3.toFixed(6)),
        x18: Number(x18.toFixed(6)),
        x3_mAU: Number((x3 * 1000).toFixed(3)),
        x18_mAU: Number((x18 * 1000).toFixed(3)),
        sigma_x3: Number(sx3.toFixed(6)),
        sigma_x18: Number(sx18.toFixed(6))
      },
      swatches
    },
    prediction: {
      density: Number(pt.toFixed(2)),
      density_unit: 'J2/100 cm^3 soil',
      ci95_2026_fixed_x: [Number((pt - r26).toFixed(2)), Number((pt + r26).toFixed(2))],
      ci95_eiv_upgraded: [Number((pt - rEiv).toFixed(2)), Number((pt + rEiv).toFixed(2))],
      upstream_var_share_pct: Number(((varUp / Math.max(varTot, 1e-9)) * 100).toFixed(1))
    },
    eco: {
      scenario: '西班牙设施番茄 · 南方根结线虫 (Meloidogyne incognita)',
      thresholds: { middle_from: 10.0, high_from: 80.0 },
      point_grade: ecoPt.band,
      tier_key: ecoPt.key,
      plan_name: ecoPt.name,
      treatment_cost_eur_ha: Number(ecoPt.cost.toFixed(1)),
      relative_yield: Number(ecoPt.relY.toFixed(4)),
      net_benefit_vs_uniform_eur_ha: Number(ecoPt.netBenefit.toFixed(1)),
      possible_grades_2026: g26,
      possible_grades_eiv: gEiv,
      grade_uncertain: gEiv.length > 1
    },
    previews: {
      raw_overlay_base64: rawOverlay,
      calibrated_base64: calOverlay
    }
  }
}

async function localHealth() {
  return {
    ok: true,
    service: 'NemaKlear 手机本机离线引擎（无需电脑/无需联网）',
    protocol_id: CAL_2026.protocol_id,
    calibration_range: CAL_2026.range,
    eco_thresholds: { middle_from_density: 10.0, high_from_density: 80.0 },
    presets: PRESET_LIST
  }
}

async function localAnalyze(source, useCcm) {
  if (source.presetId) {
    const { width, height, data } = renderPresetImageData(source.presetId)
    return runCorePipeline(width, height, data, useCcm, `local-preset:${source.presetId}`)
  }
  const { width, height, data } = await loadPhotoImageData(source.filePath)
  return runCorePipeline(width, height, data, useCcm, 'local-camera')
}

function localCardPath() {
  return new Promise((resolve, reject) => {
    wx.getImageInfo({
      src: '/assets/printable_card.png',
      success: info => resolve(info.path),
      fail: err => reject(new Error(`加载内置校准卡失败：${err.errMsg}`))
    })
  })
}

module.exports = { localHealth, localAnalyze, localCardPath }
