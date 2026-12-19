const TIERS = {
  low: { label: '低风险', index: 0 },
  middle: { label: '中风险', index: 1 },
  high: { label: '高风险', index: 2 }
}

function format(value, digits = 2) {
  return Number.isFinite(value) ? value.toFixed(digits) : '—'
}

function percent(value) {
  return Math.min(100, Math.max(0, value / 160 * 100))
}

function interval(name, key, bounds) {
  const [low, high] = bounds
  if (!Number.isFinite(low) || !Number.isFinite(high) || high < low) {
    throw new Error(`服务返回的 ${name} 区间无效。`)
  }
  return {
    name,
    key,
    text: `${format(low)} – ${format(high)}`,
    left: percent(low),
    width: percent(high) - percent(low),
    clipped: low < 0 || high > 160
  }
}

function riskTicks(active) {
  // 三段分别表示低、中、高等级。数值刻度见区间对比图。
  return Array.from({ length: 33 }, (_, i) => {
    const group = Math.floor(i / 11)
    return {
      angle: -116 + i * 7 + group * 4,
      tone: ['low', 'middle', 'high'][group],
      active: group === active
    }
  })
}

function badge(name, passed, good, bad) {
  return {
    name,
    tone: passed === true ? 'pass' : passed === false ? 'fail' : 'unknown',
    status: passed === true ? good : passed === false ? bad : '未评估'
  }
}

function rgb(values) {
  return Array.isArray(values) ? `rgb(${values.join(',')})` : 'transparent'
}

function buildReport(data) {
  const { qc, colorimetry, prediction, eco } = data
  if (!qc || typeof qc.blocked !== 'boolean') throw new Error('服务返回缺少 qc.blocked，无法判断质控状态。')
  const color = colorimetry || {}
  const result = {
    blocked: qc.blocked,
    saturated: qc.saturated,
    reasons: (qc.reasons || []).join(' · '),
    cli: qc.bridge_cli || '',
    badges: [
      badge('整体质控', qc.qc_pass, '通过', '失败'),
      badge('曝光', typeof qc.saturated === 'boolean' ? !qc.saturated : null, '正常', '过曝'),
      badge('标定范围', qc.within_calibration_range, '范围内', '超范围'),
      badge('下游传递', !qc.blocked, '放行', '阻断')
    ],
    swatches: (color.swatches || []).map(swatch => ({
      channel: swatch.channel,
      name: { Channel_3: 'Ch-3', Channel_18: 'Ch-18', Blank: 'Blank' }[swatch.channel] || swatch.channel,
      raw: rgb(swatch.raw_rgb),
      cal: rgb(swatch.cal_rgb),
      delta: format(swatch.delta_b, 1),
      a480: format(swatch.a480_mAU, 3)
    }))
  }
  // 阻断响应可能没有预测与经济决策字段。
  if (qc.blocked) return result
  if (!eco || !TIERS[eco.tier_key] || !prediction || !Number.isFinite(prediction.density)) {
    throw new Error('分析结果缺少有效的风险等级或 Mi 密度。')
  }
  const tier = TIERS[eco.tier_key]
  const fixed = interval('2026 Fixed-x', 'fixed', prediction.ci95_2026_fixed_x)
  const eiv = interval('升级 EIV', 'eiv', prediction.ci95_eiv_upgraded)
  const absorbance = color.effective_A480
  const delta = color.use_ccm ? color.delta_b_cal : color.delta_b_raw
  if (!absorbance || !delta) throw new Error('分析结果缺少 A480 或 Δb* 通道数据。')
  return Object.assign(result, {
    tier: eco.tier_key,
    grade: tier.label,
    ticks: riskTicks(tier.index),
    plan: eco.plan_name,
    cost: format(eco.treatment_cost_eur_ha),
    uncertain: eco.grade_uncertain,
    grades: (eco.possible_grades_eiv || []).join('、'),
    density: format(prediction.density),
    densityUnit: prediction.density_unit.replace('cm^3', 'cm³'),
    point: percent(prediction.density),
    intervals: [fixed, eiv],
    clipped: fixed.clipped || eiv.clipped || prediction.density < 0 || prediction.density > 160,
    eiv: eiv.text,
    fixed: fixed.text,
    share: format(prediction.upstream_var_share_pct, 1),
    x3: format(absorbance.x3_mAU, 3),
    x18: format(absorbance.x18_mAU, 3),
    b3: format(delta.ch3, 1),
    b18: format(delta.ch18, 1),
    residual: format(qc.patch_mean_dE)
  })
}

module.exports = { buildReport }
