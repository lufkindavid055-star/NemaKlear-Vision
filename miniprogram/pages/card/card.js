const { getApiBase } = require('../../utils/config')
const { downloadCard } = require('../../utils/api')
const { preview } = require('../../utils/previews')

Page({
  data: { path: '', error: '', saving: false },

  onShow() {
    const base = getApiBase()
    if (this.base !== base) {
      this.base = base
      this.loadCard()
    }
  },

  async loadCard() {
    this.setData({ path: '', error: '' })
    try {
      const path = await downloadCard(this.base)
      this.setData({ path })
    } catch (error) {
      this.setData({ error: error.message })
    }
  },

  imageError(event) {
    this.setData({ path: '', error: `校准卡图片无法显示，请检查 PNG 文件。${event.detail.errMsg}` })
  },

  goToService() {
    wx.switchTab({ url: '/pages/index/index' })
  },

  enlarge() {
    preview([this.data.path], this.data.path)
  },

  save() {
    if (this.data.saving) return
    this.setData({ saving: true })
    wx.saveImageToPhotosAlbum({
      filePath: this.data.path,
      success: () => wx.showToast({ title: '校准卡已保存', icon: 'success' }),
      fail: err => {
        if (/cancel/i.test(err.errMsg)) return
        if (/auth|deny|denied|permission/i.test(err.errMsg)) {
          this.requestAlbumAccess()
          return
        }
        wx.showModal({ title: '保存失败', content: err.errMsg, showCancel: false })
      },
      complete: () => this.setData({ saving: false })
    })
  },

  requestAlbumAccess() {
    wx.showModal({
      title: '需要相册写入权限',
      content: '请在小程序设置中开启“保存到相册”。如仍无法保存，请检查手机系统中微信的照片权限。',
      confirmText: '去设置',
      success: res => {
        if (!res.confirm) return
        wx.openSetting({
          success: settings => {
            if (settings.authSetting['scope.writePhotosAlbum']) this.save()
          },
          fail: err => wx.showModal({ title: '无法打开设置', content: err.errMsg, showCancel: false })
        })
      }
    })
  }
})
