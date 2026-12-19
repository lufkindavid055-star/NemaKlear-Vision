const OFFLINE_BASE = 'local://offline'
const DEFAULT_API_BASE = OFFLINE_BASE

function isOfflineBase(base) {
  return !base || base === OFFLINE_BASE || base === 'local'
}

function getApiBase() {
  return wx.getStorageSync('api_base') || DEFAULT_API_BASE
}

function normalizeBase(value) {
  const base = String(value || '').trim().replace(/\/+$/, '')
  if (base === OFFLINE_BASE || base === 'local') return OFFLINE_BASE
  const match = /^https?:\/\/([a-z0-9.-]+|\[[a-f0-9:]+\])(?::(\d{1,5}))?$/i.exec(base)
  if (!match || (match[2] && (Number(match[2]) < 1 || Number(match[2]) > 65535))) {
    throw new Error('请输入 local://offline（离线模式）或完整服务地址如 http://192.168.1.10:8766。')
  }
  return base
}

module.exports = { OFFLINE_BASE, DEFAULT_API_BASE, isOfflineBase, getApiBase, normalizeBase }
