const { isOfflineBase } = require('./config')
const { localHealth, localAnalyze, localCardPath } = require('./local_engine')

let pending = 0

function connectionError(base, detail) {
  const error = new Error(
    `无法连接 ${base}。可点击右上角设置改为 local://offline 使用手机本机离线直算，或确认后端服务已启动。\n${detail}`
  )
  error.offline = true
  return error
}

function readResponse(res, path) {
  let body = res.data
  if (typeof body === 'string') {
    try {
      body = JSON.parse(body)
    } catch (error) {
      throw new Error(`${path} 返回了无效 JSON（HTTP ${res.statusCode}），请核对服务地址。`)
    }
  }
  if (res.statusCode !== 200 || !body || body.ok !== true) {
    const reason = body && (body.error || body.message || body.detail)
    throw new Error(`${path} 请求失败（HTTP ${res.statusCode}）${reason ? ' · ' + reason : ''}`)
  }
  return body
}

async function withLoading(title, fn) {
  if (pending++ === 0) wx.showLoading({ title, mask: true })
  try {
    return await fn()
  } finally {
    if (--pending === 0) wx.hideLoading()
  }
}

async function send(method, base, path, title, options) {
  return withLoading(title, async () => {
    const res = await new Promise((resolve, reject) => {
      const params = Object.assign({
        url: base + path,
        timeout: 60000,
        success: resolve,
        fail: err => reject(connectionError(base, err.errMsg))
      }, options)
      if (method === 'uploadFile') wx.uploadFile(params)
      else if (method === 'downloadFile') wx.downloadFile(params)
      else wx.request(params)
    })
    if (method === 'downloadFile') {
      if (res.statusCode !== 200 || !res.tempFilePath) {
        throw new Error(`校准卡下载失败（HTTP ${res.statusCode}），请检查 ${base}${path}。`)
      }
      return res.tempFilePath
    }
    return readResponse(res, path)
  })
}

async function health(base) {
  if (isOfflineBase(base)) {
    return localHealth()
  }
  const data = await send('request', base, '/api/health', '正在连接服务', {
    method: 'GET', timeout: 8000
  })
  if (!Array.isArray(data.presets)) throw new Error('健康检查缺少 presets 样本列表，请核对服务版本。')
  return data
}

function analyze(base, source, useCcm) {
  if (isOfflineBase(base)) {
    return withLoading('本机离线分析中', () => localAnalyze(source, useCcm))
  }
  if (source.presetId) {
    return send('request', base, '/api/preset', '正在分析样本', {
      method: 'POST',
      header: { 'Content-Type': 'application/json' },
      data: { preset_id: source.presetId, use_ccm: useCcm }
    })
  }
  return send('uploadFile', base, '/api/analyze', '正在上传分析', {
    filePath: source.filePath,
    name: 'image',
    formData: { use_ccm: useCcm ? 'true' : 'false' }
  })
}

function downloadCard(base) {
  if (isOfflineBase(base)) {
    return withLoading('加载内置校准卡', () => localCardPath())
  }
  return send('downloadFile', base, '/api/card/printable', '正在下载校准卡', { timeout: 20000 })
}

module.exports = { health, analyze, downloadCard }
