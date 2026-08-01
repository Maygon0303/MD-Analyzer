# MD-Analyzer

分子动力学分析工具，双版本架构：**Streamlit 网页版**（`app.py`）+ **Tkinter 桌面版**（`desktop_app.py`）。对 LAMMPS 轨迹文件进行多种分析：密度分布、RDF/CN、MSD、H-Bond、相互作用能、频谱热流、VDOS、PPR。

## 项目结构

```
MD-Analyzer/
├── desktop_app.py       # 桌面版（tkinter + matplotlib Agg，独立 exe 分发）
├── app.py               # Streamlit 网页版（plotly 图表，浏览器运行）
├── launcher.py          # PyWebView 启动器（网页版嵌入桌面窗口）
├── core/                # 共享模块
│   ├── state.py         # AppState dataclass（共享状态，不依赖任何 UI 框架）
│   ├── loader.py        # MDAnalysis 文件加载 + 原子类型检测
│   ├── density.py       # 密度分布计算（沿坐标轴）
│   ├── selector.py      # 区域选择 + 密度图表渲染 + filter_atoms_spatial
│   ├── exporter.py      # 数据/图片导出 + 配置保存/加载
├── analyzers/           # 可插拔分析模块（插件架构）
│   ├── rdf/             # RDF 分析器: g(r)/CN(r)（MDAnalysis InterRDF）
│   ├── msd/             # MSD 分析器: 均方位移 + 扩散系数
│   ├── hbond/           # H-Bond 分析器: 氢键识别 + C(t) + 寿命拟合
│   ├── interface_energy/ # 相互作用能: LAMMPS run 0 单点能计算
│   ├── spectral_heatflux/ # 频谱热流: 力-速度互谱 + FFT
│   ├── vdos/            # VDOS: 速度自相关 → 振动态密度 + K-L 散度 + IAR
│   ├── ppr/             # PPR: 逐原子 VDOS → 声子模态参与率
├── docs/
│   ├── spec.md          # 设计规格书
│   ├── plan.md          # 实施计划
│   ├── manual.md        # 用户手册（中文）
├── requirements.txt     # pip 依赖
├── build_exe.bat        # PyInstaller 打包脚本（Windows 侧）
├── run.bat / run.sh     # 开发启动脚本
```

## 架构原则

1. **`core/` 不依赖 `analyzers/`**：`core/` 包含所有分析器共享的基础设施，绝不 import `analyzers/`
2. **`analyzers/` 插件式扩展**：每个分析类型一个子包，暴露统一接口（`ANALYZER_META`, `compute`, `render_sidebar`, `render_results`, `render_summary`, `build_export_data`）。新增分析 = 新增子包，不改 `core/` 或 `app.py`
3. **`AppState`** 是唯一共享状态：`core/` 写入 core 字段（universe, atom_types, axis, regions），分析器写入自己的命名空间（`state.rdf`, `state.msd` 等）
4. **桌面版和网页版共享所有计算逻辑**：差异仅在前端渲染层（matplotlib Agg vs plotly）
5. **所有数据来源统一**：从总侧边栏加载的 `state.universe` 获取轨迹数据（坐标、速度、力），分析器不再独立加载文件（频谱热流和 IAR 除外，它们需要特殊的力轨迹文件）

## 共享区域选择系统

所有分析器标签页使用统一的 `_build_region_ui` 方法创建区域选择控件（`_make_scrollable` 包裹）：

- **Interface mode**：开关，勾选后显示表面原子选择 + 截断/余量参数
- **Box**：X/Y/Z 坐标范围（min~max），Auto 按钮自动读取盒子尺寸
- **Spherical**：球心坐标 (cx,cy,cz) + 内半径 r_min + 外半径 r_max
- **Full / Custom**：模式切换

区域参数以 flat keys 存储在分析器的 namespace 中（如 `state.rdf["x_min"]`, `state.rdf["r_max"]` 等），`filter_atoms_spatial()` 函数统一读取。

## 桌面版关键开发规范

### 新建分析器标签页必须遵守

1. **侧边栏必须用 `_make_scrollable`**：`settings_outer, settings = self._make_scrollable(outer, width=280)` → `settings_outer.pack(side=tk.LEFT, fill=tk.Y, padx=(2,0), pady=2)`
2. **不能覆盖 `_build_summary_tab`**：每次加新标签页时务必确认该方法存在。`grep -c "def _build_summary_tab" desktop_app.py` 必须为 1
3. **`_build_ui` 中调用** `self._build_summary_tab()` 必须保留
4. **区域选择用 `_build_region_ui`**，参数存储在 `self._xx_region_vars` dict 中
5. **导出按钮必须有"图片"和"数据"两种**，无数据时弹窗提示

### tkinter + matplotlib 兼容性（Windows 高危）

- **不能 `class App(tk.Tk)`** + `FigureCanvasTkAgg` → 静默 C 层崩溃。必须用组合：`self.root = tk.Tk()`
- **后端必须用 `matplotlib.use("Agg")`** → `fig.savefig(buf, "png")` → `tk.PhotoImage(data=...)` 显示。不能用 TkAgg
- **所有 `fig.savefig()` 必须通过 `self.root.after(0, callback)` 延迟执行**，避免 GUI 线程冲突
- **`fig.tight_layout()` 在 Tkinter+Agg 下可能崩溃** → 用 `fig.subplots_adjust()` 替代
- 字体配置：`font.serif = ['Times New Roman', 'SimHei', 'Microsoft YaHei']`

### PyInstaller 打包（仅 Windows conda 环境）

- scipy 依赖 MKL DLL（`libblas.dll`, `libcblas.dll`, `liblapack.dll`, `mkl_rt.2.dll` 等），PyInstaller 无法自动收集
- 必须手动 `--add-binary Library\bin\<dll>;.` 10+ 个 DLL
- MDAnalysis 内部 pkdtree 依赖 scipy，不能 exclude scipy
- Streamlit/plotly 必须懒加载（函数内 import），否则 exe 报 `PackageNotFoundError`
- 最终 exe ~209MB，目标电脑无需安装 Python 或任何依赖
- 详见 `build_exe.bat` 中的完整命令行

### 多任务引擎

- `self._tasks` 列表，每个 task dict：`{id, type, name, params, status, thread, results}`
- 任务类型：`density`（同步，毫秒级）和 `rdf`/`msd`/`hbond`/`ifenergy`/`shf`/`vdos`/`ppr`（异步，`ComputeThread` 线程）
- 每个分析器有独立的 `_run_xx_task` / `_on_xx_done` / `_render_xx` 方法
- `ComputeThread` 接收 `compute_fn` + `ns_key` 参数，支持 pause/resume/kill（threading.Event）
- 同时只允许一个 running 任务
- 进度轮询：`_poll_compute` 每 200ms 更新任务卡片

## 所有分析器速览

| 分析器 | 目录 | 输入 | 引擎依赖 | 输出 |
|--------|------|------|----------|------|
| 密度分布 | (标签页) | data+轨迹 | NumPy | 原子数分布图 |
| RDF | `analyzers/rdf/` | data+轨迹 | MDAnalysis InterRDF | g(r)+CN(r) 图 |
| MSD | `analyzers/msd/` | data+轨迹 | MDAnalysis | MSD(t)+D 图 |
| H-Bond | `analyzers/hbond/` | data+轨迹 | MDAnalysis HBA | C(t)+τ 图 |
| 相互作用能 | `analyzers/interface_energy/` | data+in文件 | LAMMPS (pip install lammps) | 三线表 |
| 频谱热流 | `analyzers/spectral_heatflux/` | 力轨迹×N | NumPy FFT | 频谱图 |
| VDOS | `analyzers/vdos/` | data+轨迹(速度) | NumPy FFT | VDOS 图 + K-L 表 + IAR 表 |
| PPR | `analyzers/ppr/` | data+轨迹(速度) | NumPy FFT | PPR 图 |

## 区域选择流程图

```
用户选择: Interface mode? [Y/N]
  ├─ Y → 表面标记原子类型 + 截断/余量 → 自动检测界面层
  └─ N → 类型: [Box / Spherical]
           └─ 模式: [Full / Custom]
                └─ Custom:
                     Box → X/Y/Z min/max
                     Spherical → cx/cy/cz + r_min/r_max
```

## 开发环境

| 层级 | 位置 |
|------|------|
| WSL 项目代码 | `~/MD-Analyzer/`（ext4） |
| Conda 环境 | `~/miniconda3/envs/mdanalysis-env/` |
| 原始数据 | `/mnt/d/case4now/`（跨文件系统只读） |
| Windows 项目副本 | `F:\NEW Projection\MD-Analyzer\`（仅 exe 打包） |
| Windows conda | `C:\Users\zzc\.conda\envs\mdanalysis-env` |
| WSL 发行版 | Ubuntu 24.04.2 LTS (WSL2) |

### 快速启动

```bash
# WSL 内
source ~/miniconda3/etc/profile.d/conda.sh && conda activate mdanalysis-env

# Streamlit 网页版
cd ~/MD-Analyzer && streamlit run app.py

# 桌面版（需要 WSLg）
cd ~/MD-Analyzer && python desktop_app.py
```

## RDF 计算逻辑

1. 从 `state.universe` 中按类型选择原子
2. 根据 `state.rdf` 的空间区域参数应用空间过滤（`filter_atoms_spatial`）
3. 使用 `MDAnalysis.analysis.rdf.InterRDF` 计算 g(r)
4. 使用 `MDAnalysis.lib.distances.distance_array` 直接计算 CN(r)
5. 内循环中检查 `_kill_event`/`_pause_event` 支持中断
6. 返回 `{pair_key: {r, g, cn, n_ref, n_tgt, peaks, error}}` 字典

## MSD 计算逻辑

1. 从 `state.universe` 按类型选择原子，使用 `filter_atoms_spatial` 过滤
2. 逐帧 unwrap 坐标（检测跨越半盒子的跳跃）
3. 计算 MSD(t) = <|r(t)-r(0)|²>，可选扣除 COM 漂移
4. 线性拟合 MSD = 6Dt + C → D × 10 = D (×10⁻⁹ m²/s)
5. 引擎也支持 `auto_mode`（界面检测），通过 `state.msd["region_type"] == "interface"` 激活
6. 选择格式：`[(type_ids, label), ...]`

## 未来计划

- MSD（均方位移）— `analyzers/msd/` ✅ 已完成
- H-Bond 分析 — `analyzers/hbond/` ✅ 已完成
- 相互作用能 — `analyzers/interface_energy/` ✅ 已完成
- 频谱热流 — `analyzers/spectral_heatflux/` ✅ 已完成
- VDOS — `analyzers/vdos/` ✅ 已完成（含 K-L 散度 + IAR）
- PPR — `analyzers/ppr/` ✅ 已完成
- 密度分布独立分析器 — `analyzers/density_profile/` 待定
- 取向分析（cosθ）— `analyzers/orientation/` 待定
- 驻留时间 — `analyzers/residence/` 待定
