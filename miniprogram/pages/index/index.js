const api = require('../../utils/api')
const { getApiBase, normalizeBase, DEFAULT_API_BASE } = require('../../utils/config')
const { buildReport } = require('../../utils/report')
const { savePreviews, cleanPreviews, preview } = require('../../utils/previews')

function presetView(item) {
  const parts = item.title.split(/\s*·\s*/)
  return {
    id: item.id,
    name: parts[0],
    scene: parts.slice(1).join(' · '),
    subtitle: item.subtitle,
    tone: { T0_B80: 'low', T40_B80: 'middle', T120_B80: 'high', T120_B200_SAT: 'over' }[item.id] || 'over'
  }
}

Page({
  data: {
    state: 'connecting',
    presets: [],
    selectedId: '',
    sourceLabel: '',
    useCcm: true,
    report: null,
    paths: ['', ''],
    imageIndex: 0,
    previewError: '',
    busy: false,
    error: '',
    settingsOpen: false,
    draft: '',
    testStatus: '',
    testError: ''
  },

  onLoad() {
    this.base = getApiBase()
    cleanPreviews()
    this.connect()
  },

  async connect() {
    if (this.data.busy) return
    this.setData({ state: 'connecting', busy: true, error: '' })
    try {
      const health = await api.health(this.base)
      this.setData({ presets: health.presets.map(presetView), state: 'online', busy: false })
      const source = this.retry ? this.retry.source : this.lastSource || { presetId: 'T40_B80' }
      if (source.presetId && !health.presets.some(p => p.id === source.presetId)) {
        this.setData({ error: `服务未提供样本 ${source.presetId}，请手动选择其他样本或上传图片。` })
        return
      }
      await this.run(source, this.retry ? this.retry.useCcm : this.data.useCcm)
    } catch (error) {
      this.setData({ state: 'offline', error: error.message, busy: false })
    }
  },

  async run(source, useCcm = this.data.useCcm) {
    if (this.data.busy) return
    const previous = this.data.useCcm
    this.setData({ busy: true, error: '', useCcm })
    try {
      const data = await api.analyze(this.base, source, useCcm)
      const report = buildReport(data)
      const { paths, previewError } = await savePreviews(data.previews || {})
      this.lastSource = source
      this.retry = null
      const imageIndex = paths[this.data.imageIndex] ? this.data.imageIndex : (paths[1] ? 1 : 0)
      this.setData({
        state: 'online',
        report,
        paths,
        previewError,
        imageIndex,
        selectedId: source.presetId || '',
        sourceLabel: source.presetId || source.label,
        useCcm: data.colorimetry && typeof data.colorimetry.use_ccm === 'boolean'
          ? data.colorimetry.use_ccm : useCcm
      }, () => cleanPreviews(paths))
    } catch (error) {
      this.retry = { source, useCcm }
      this.setData({
        useCcm: previous,
        state: error.offline ? 'offline' : this.data.state,
        error: `${error.message}${this.data.report ? ' 当前仍显示上一次成功的结果。' : ''}`
      })
      wx.pageScrollTo({ scrollTop: 0, duration: 200 })
    } finally {
      this.setData({ busy: false })
    }
  },

  choosePreset(event) {
    this.run({ presetId: event.currentTarget.dataset.id })
  },

  choosePhoto(event) {
    if (this.data.busy) return
    const type = event.currentTarget.dataset.type
    wx.chooseMedia({
      count: 1,
      mediaType: ['image'],
      sourceType: [type],
      sizeType: ['original'],
      success: res => this.run({
        filePath: res.tempFiles[0].tempFilePath,
        label: type === 'camera' ? '现场拍摄' : '相册照片'
      }),
      fail: err => {
        if (/cancel/i.test(err.errMsg)) return
        wx.showModal({
          title: '无法获取图片',
          content: `请检查相机或照片权限。\n${err.errMsg}`,
          confirmText: '去设置',
          success: res => { if (res.confirm) wx.openSetting({}) }
        })
      }
    })
  },

  changeCcm(event) {
    this.run(this.lastSource, event.detail.value)
  },

  switchImage(event) {
    this.setData({ imageIndex: Number(event.currentTarget.dataset.index) })
  },

  enlarge() {
    preview(this.data.paths, this.data.paths[this.data.imageIndex])
  },

  imageError(event) {
    this.setData({ previewError: `预览图加载失败 · ${event.detail.errMsg}` })
  },

  copyCommand() {
    wx.setClipboardData({
      data: this.data.report.cli,
      fail: err => wx.showModal({ title: '复制失败', content: err.errMsg, showCancel: false })
    })
  },

  openSettings() {
    this.setData({ settingsOpen: true, draft: this.base, testStatus: '', testError: '' })
  },

  closeSettings() {
    this.setData({ settingsOpen: false })
  },

  editAddress(event) {
    this.setData({ draft: event.detail.value, testStatus: '', testError: '' })
  },

  resetAddress() {
    this.setData({ draft: DEFAULT_API_BASE, testStatus: '', testError: '' })
  },

  async testConnection() {
    this.setData({ testStatus: '', testError: '' })
    try {
      const info = await api.health(normalizeBase(this.data.draft))
      this.setData({ testStatus: `已连接 · ${info.service} · ${info.presets.length} 个样本` })
    } catch (error) {
      this.setData({ testError: error.message })
    }
  },

  saveAddress() {
    let base
    try {
      base = normalizeBase(this.data.draft)
      wx.setStorageSync('api_base', base)
    } catch (error) {
      this.setData({ testError: error.message || error.errMsg })
      return
    }
    if (base !== this.base) {
      this.base = base
      this.lastSource = null
      this.retry = null
      this.setData({ report: null, paths: ['', ''], imageIndex: 0, presets: [], selectedId: '', sourceLabel: '' })
      cleanPreviews()
    }
    this.closeSettings()
    this.connect()
  }
})
