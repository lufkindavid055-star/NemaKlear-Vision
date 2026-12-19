// 大图不经过 setData，落盘后 image 和全屏预览共用同一路径。
const fs = wx.getFileSystemManager()
let sequence = 0

function writeImage(uri, name) {
  if (!uri) return Promise.resolve('')
  const header = /^data:image\/(jpeg|jpg|png|webp);base64,/i.exec(uri)
  if (!header) return Promise.reject(new Error('预览图格式错误，请检查后端返回的图片。'))
  const filePath = `${wx.env.USER_DATA_PATH}/nk-${name}-${Date.now()}-${++sequence}.${header[1]}`
  return new Promise((resolve, reject) => {
    fs.writeFile({
      filePath,
      data: uri.slice(header[0].length),
      encoding: 'base64',
      success: () => resolve(filePath),
      fail: err => reject(new Error(`预览图写入失败 · ${err.errMsg}`))
    })
  })
}

function cleanPreviews(keep = []) {
  const dirPath = wx.env.USER_DATA_PATH
  fs.readdirSync(dirPath).forEach(name => {
    const filePath = `${dirPath}/${name}`
    if (/^nk-(raw|cal)-\d+-\d+\.(jpeg|jpg|png|webp)$/i.test(name) && !keep.includes(filePath)) {
      fs.unlink({ filePath, fail: err => console.warn('清理预览图失败', err.errMsg) })
    }
  })
}

async function savePreviews(previews = {}) {
  const errors = []
  function onError(error) {
    errors.push(error.message)
    return ''
  }
  const paths = await Promise.all([
    writeImage(previews.raw_overlay_base64, 'raw').catch(onError),
    writeImage(previews.calibrated_base64, 'cal').catch(onError)
  ])
  return { paths, previewError: errors.join('\n') }
}

function preview(paths, current) {
  wx.previewImage({
    current,
    urls: paths.filter(Boolean),
    fail: err => wx.showModal({ title: '预览失败', content: err.errMsg, showCancel: false })
  })
}

module.exports = { cleanPreviews, savePreviews, preview }
