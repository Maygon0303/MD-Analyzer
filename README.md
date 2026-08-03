# MD-Analyzer

<div align="center">

**🌏 [English](README.en.md) | 简体中文**

</div>


分子动力学（MD）轨迹后处理分析工具箱，基于 [MDAnalysis](https://www.mdanalysis.org/) 对 LAMMPS 模拟轨迹进行多种分析，提供 **Streamlit 网页版** 与 **Tkinter 桌面版** 双版本。

## 功能特性

- **密度分布**：沿坐标轴的密度分布计算与区域筛选
- **统一区域选择**：RDF、MSD、氢键、VDOS、PPR、界面相互作用能等分析支持 Box / Spherical / Interface 区域模式，可对指定局部区域单独计算（频谱热流为界面专用分析）
- **径向分布函数**：RDF g(r) / 配位数 CN(r)（MDAnalysis InterRDF）
- **均方位移**：MSD 与扩散系数
- **氢键分析**：氢键识别 + 时间相关函数 C(t) + 寿命拟合
- **界面相互作用能**：基于 LAMMPS `run 0` 单点能计算
- **频谱热流**：力-速度互谱 + FFT 分析
- **振动态密度**：VDOS（速度自相关 → 振动态密度，支持 K-L 散射与 IAR）
- **声子态参与率**：PPR（逐原子 VDOS → 声子模式参与率）
- **双版本界面**：网页版（Plotly 交互图表）与桌面版（tkinter + matplotlib）
- **插件式架构**：新增分析器只需新增子包，无需改动 `core/` 或 `app.py`

## 项目结构

```text
MD-Analyzer/
├── app.py                 # Streamlit 网页版入口（plotly 图表）
├── desktop_app.py         # 桌面版（tkinter + matplotlib Agg，独立 exe 分发）
├── launcher.py            # PyWebView 启动器（网页版嵌入桌面窗口）
├── core/                  # 共享模块
│   ├── state.py           # AppState 共享状态
│   ├── loader.py          # MDAnalysis 文件加载 + 原子类型检测
│   ├── density.py         # 密度分布计算
│   ├── selector.py        # 区域选择 + 密度图表渲染
│   └── exporter.py        # 数据/图片导出 + 配置保存/加载
├── analyzers/             # 可插拔分析模块
│   ├── rdf/               # RDF g(r) / CN(r)
│   ├── msd/               # 均方位移 + 扩散系数
│   ├── hbond/             # 氢键识别 + C(t) + 寿命拟合
│   ├── interface_energy/  # 界面相互作用能
│   ├── spectral_heatflux/ # 频谱热流
│   ├── vdos/              # 振动态密度 VDOS
│   └── ppr/               # 声子态参与率 PPR
├── docs/
│   ├── spec.md            # 设计规格书
│   ├── plan.md            # 实施计划
│   └── manual.md          # 用户手册（中文）
├── requirements.txt       # pip 依赖
├── build_exe.bat          # PyInstaller 打包脚本（Windows）
└── run.bat                # 开发启动脚本
```

## 快速开始

### 环境要求

- Python 3.10+
- 推荐使用 conda 创建独立环境

### 安装依赖

```bash
conda create -n mdanalysis-env python=3.11
conda activate mdanalysis-env
pip install -r requirements.txt
```

### 运行

```bash
# 网页版（推荐，浏览器访问 http://localhost:8501）
streamlit run app.py

# 桌面启动器（PyWebView 原生窗口）
python launcher.py

# 桌面版（tkinter）
python desktop_app.py
```

### 打包为 EXE（Windows）

双击 `build_exe.bat` 即可，产物为 `MD-Analyzer.exe`（请按本机环境修改脚本中的 conda 路径）。

## 文档

- [用户手册](docs/manual.md)（中文）
- [设计规格书](docs/spec.md)
- [实施计划](docs/plan.md)

## 依赖

`streamlit` · `MDAnalysis` · `plotly` · `numpy` · `kaleido`

## 许可

本项目采用 [MIT 许可证](LICENSE)。
