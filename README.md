# NemaKlear-Vision

> **面向 NKU-China 2026 iGEM 金奖项目（NemaKlear）的上游手机视觉校准、自动质控与误差传递（EIV）闭环系统**  
> 在不修改 2026 冻结模型一字节的前提下，精准补齐上一代开发者在原仓库中遗留的“田间手机拍照 → 自动质控 → 等效 $A_{480}$ 桥接 → 误差传播 → 经济决策”最后一公里。

[![Protocol](https://img.shields.io/badge/Protocol-SIM__V4__A480-0d9488.svg)](#一问题诊断来自-nku-china-2026-原代码的-4-个真实遗留缺口)
[![WeChat MiniProgram](https://img.shields.io/badge/WeChat%20MiniProgram-On--Device%20Offline-10b981.svg)](#四快速运行指南)
[![Python](https://img.shields.io/badge/Python-3.11%2B%20Zero--Dep%20API-3b82f6.svg)](#四快速运行指南)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-64748b.svg)](#六致谢与数据溯源声明)

---

## 在线体验（开启 GitHub Pages 后可直接点击）

- **电脑端交互演示**：打开仓库根目录 [`index.html`](./index.html)（或 GitHub Pages 主页）
- **手机端 PWA（支持 iPhone Safari 拍照与添加到主屏幕）**：打开 [`mobile.html`](./mobile.html)
- **可打印实体校准检测卡（300 DPI）**：[`assets/nemaklear_card_printable.pdf`](./assets/nemaklear_card_printable.pdf)
- **微信小程序源码（内置本机离线直算引擎，无需电脑/Wi-Fi）**：[`miniprogram/`](./miniprogram/)

---

## 一、问题诊断：来自 NKU-China 2026 原代码的 4 个真实遗留缺口

在研读 NKU-China 2026 官方仓库（`CJerryR/NKU26-wiki` / `vendor/nemaklear-original/`）源码后，本项目聚焦并工程化解决了上一代团队明确记录或预留的 4 个核心缺口：

| 遗留缺口 | 2026 原仓库精确出处 | 落地痛点 | NemaKlear-Vision 的解决方案 |
| :--- | :--- | :--- | :--- |
| **Gap #1：上游读色与自动质控缺失** | `bridge.py` L66–67 预留 `--saturated` 与 `--qc-failed` 钩子；`START-HERE.md` 注明当前仅支持人工输入吸光度 | 田间无分光光度计；手机拍照存在透视倾斜、色温偏色与闪光灯过曝，原始 RGB 漂移严重 | **实体校准卡 + 四角定位 DLT 单应性矫正 + 线性 RGB 分通道抗过曝加权岭回归 CCM + 自动质控**：色卡残差 $\Delta E > 4.5$ 自动置位 `--qc-failed`，试纸/空白饱和自动置位 `--saturated` |
| **Gap #2：Ch-18 光学尺度瓶颈** | `endpoints.csv` 显示 Ch-3 达 `46.5 mAU`，但靶标 Ch-18 仅 `0–6.86 mAU`（`10` 阈值处仅 `0.12 mAU`） | 1 cm 液相 `0.12 mAU` 光强衰减仅 `0.03%`，普通 8-bit 手机直拍 SNR < 1 | 建立 **CIE Lab $\Delta b^*$ ↔ 等效 $A_{480}$ 光学桥接模型**，并定量证明**试纸条浓缩增程 + 470 nm 蓝光 LED 甜菜黄素暗场荧光双模**可打穿低浓度阈值区 |
| **Gap #3：OLS 忽略拍照与空白噪声** | `calibration.py` L60–61 注明 `assumes fixed x; excludes blank uncertainty`；`calibration.json` 中 $\beta_{18} = 57028.76$ | 极大斜率放大读色噪声，原 `fixed-x` 区间漏算上游误差，导致阈值边缘过度自信分级 | 升级为 **Errors-in-Variables (EIV) 误差传播**：将 6 色块残差 $\Delta E$ 动态映射为拍照噪声并通过雅可比矩阵传播进 2026 原回归方差 |
| **Gap #4：高代价误判风险** | `eco.json` 西班牙设施番茄阈值：`低 <10 / 中 10–80 / 高 ≥80 J2/100 cm³`（对应成本 `0 / 220 / 2,700 EUR/ha`） | 跨阈值误判带来高额减产或 `2,480 EUR/ha` 防治成本跳变 | 完整复现 2026 Seinhorst 产量损失模型，结合 EIV 跨阈值 `grade_uncertain` 触发低成本复测，显著压降预期经济后悔（Expected Regret） |

---

## 二、核心定量验证结果

### 1. Gap #1：跨 5 种田间光照的色彩校准与自动过曝拦截
通过**通道级过曝降权的线性 RGB 加权岭回归 CCM**（解决暖光/闪光灯下红通道截断毒化传统 CCM 的经典问题），在通过质控的 4 种极端光照下（日光 / 暖光 3000K / 冷光 8500K / 阴影 0.52×），**$\Delta b^*$ RMSE 从 `9.50` 降至 `0.50 Lab`（误差直降 94.7%）**；面对闪光灯直射导致试纸本体饱和的场景，自动触发 `--saturated` 门控并阻断误读。

![Gap #1 CCM Lighting & Auto QC Validation](./assets/fig1_ccm_lighting_validation.png)

### 2. Gap #2：真实 `endpoints.csv` 光学瓶颈发现与 470 nm 荧光双模增益
直接加载 NKU-China 2026 的 9 组 `endpoints.csv` 终点数据与 7 边凸包，揭示 Ch-3 / Ch-18 存在 7 倍量级不对称；通过 SNR 模型证明：仅靠可见光在 `10 J2/100 cm³` 低阈值附近受限，而利用甜菜黄素天然荧光（Ex ~470 nm / Em ~510 nm）配合低成本蓝光 LED 与滤光片可将低密度 SNR 抬过 `LOD = 3`。

![Gap #2 Optical Bottleneck & 470nm Fluorescence Gain](./assets/fig2_optical_bottleneck_and_fluorescence.png)

### 3. Gap #3 & #4：EIV 误差传播与西班牙设施番茄经济误判后悔（EUR/ha）
将上游拍照+空白误差以 EIV 形式并入 2026 冻结回归方程后，结合 `eco.json` 的 Seinhorst 曲线进行蒙特卡洛模拟：未校准手机误判峰值经济后悔高达 **`7,037 EUR/ha`**，引入 **CCM 校准 + EIV 跨阈值复测**后峰值后悔大幅腰斩，且在 `[30, 80]` 核心区间的误判后悔趋近于 0。

![Gap #3 & #4 EIV Propagation & Economic Regret](./assets/fig3_eiv_and_economic_risk.png)

### 4. 可打印实体校准检测卡（已对齐 2026 协议与三通道槽位）

![Printable Field Calibration Card](./assets/nemaklear_card_printable.png)

---

## 三、仓库目录结构

```text
NemaKlear-Vision/
├── index.html                           # 桌面端零依赖交互 Web Demo（GitHub Pages 入口）
├── mobile.html                          # 手机端 PWA（支持 iPhone Safari 拍照与离线使用）
├── manifest.webmanifest                 # PWA 清单配置
├── miniprogram/                         # 原生微信小程序前端（内置 utils/local_engine.js 本机离线直算）
├── backend/
│   ├── server.py                        # 零额外依赖 Python REST API（兼容 wx.uploadFile）
│   └── test_api.py                      # 5 项端到端 API 契约自动化测试
├── core/
│   ├── generate_card.py                 # 300 DPI 标准校准卡生成器（PNG + PDF）
│   ├── nemaklear_cv.py                  # 四角定位、8点 DLT 单应性矫正、分通道抗过曝 CCM、CIE Lab
│   ├── nemaklear_upstream_bridge.py     # 对接 2026 冻结参数的光学桥接 + EIV + Eco 决策引擎
│   └── run_legacy_gap_benchmarks.py     # 一键复现全部 3 张定量图与 4 张 2026 样本测试图
├── data/nku26_reference/                # 原样引用的 NKU-China 2026 冻结参数 (calibration.json, eco.json, endpoints.csv)
└── assets/                              # 论文级验证图、可打印校准卡与 demo_samples 测试图
```

---

## 四、快速运行指南

### 方式 A：微信小程序（支持单部 iPhone 100% 离线运行）
1. 打开 **微信开发者工具** → 点击 **导入** → 选择本仓库的 `miniprogram/` 目录（AppID 可直接点 **测试号**）。
2. 默认地址已设为 **`local://offline`**（通过微信原生 `wx.createOffscreenCanvas` 在手机本机完成全套视觉矫正与 EIV 计算，**无需电脑后端、无需联网**）；如需连接 Python 后端，可在右上角 ⚙️ 设置中改为 `http://<IP>:8766`。

### 方式 B：Python 零依赖后端 & 自动化测试（仅需 `numpy` + `pillow` + `matplotlib`）
```bash
# 1. 运行 5 项端到端 API 契约测试（验证 /api/health, /api/preset, /api/analyze, /api/card/printable）
python backend/test_api.py

# 2. 启动微信小程序 / Web 后端服务（默认端口 8766）
python backend/server.py --port 8766

# 3. 复现全部 3 张定量基准图与 4 张田间模拟测试图
python core/run_legacy_gap_benchmarks.py
```

### 方式 C：浏览器直接打开
双击本地 [`index.html`](./index.html) 或 [`mobile.html`](./mobile.html)，即可零配置离线交互体验。

---

## 五、API 契约速览（`backend/server.py`）

- `GET /api/health`：返回服务状态、2026 协议号及 4 个内置样本列表
- `POST /api/preset`：输入 `{"preset_id": "T40_B80", "use_ccm": true}` 运行内置 2026 场景
- `POST /api/analyze`：支持 `multipart/form-data`（`wx.uploadFile` 字段名 `image`）或 JSON `image_base64`，返回四角坐标、自动 QC 标志（`qc_pass` / `saturated` / `bridge_cli`）、等效 $A_{480}$、Fixed-`x` 与 EIV 95% 区间、西班牙番茄经济分级及 Base64 矫正前后预览图
- `GET /api/card/printable`：下载 300 DPI 标准校准检测卡 PNG

---

## 六、致谢与数据溯源声明

- 本项目所引用的冻结模型参数与模拟终点数据（`data/nku26_reference/calibration.json`、`eco.json`、`endpoints.csv`）原样源自 **NKU-China 2026 iGEM 团队（Team #6303, NemaKlear）** 公开仓库（[gitlab.igem.org/2026/nku-china](https://gitlab.igem.org/2026/nku-china) / [github.com/CJerryR/NKU26-wiki](https://github.com/CJerryR/NKU26-wiki)，遵循 CC BY 4.0 协议）。
- 仓库中的跨光照基准测试图（`assets/demo_samples/nku26_*.png`）基于上述 2026 模拟终点数据与物理光学成像仿真器生成，用于在无湿实验工程酵母条件下进行严格可控真值（Ground-Truth）的跨光照定量评测；实际落地工程酵母试纸条时，仅需以实测浓度梯度替换光学标定查找表即可无缝对接同一套上游视觉与 EIV 框架。
