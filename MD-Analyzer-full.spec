# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_dynamic_libs
from PyInstaller.utils.hooks import collect_submodules

binaries = []
hiddenimports = ['MDAnalysis.lib.formats.cython_util', 'MDAnalysis.lib.formats.libmdaxdr', 'MDAnalysis.lib.formats.libdcd', 'MDAnalysis.lib.c_distances', 'MDAnalysis.lib.c_distances_openmp', 'MDAnalysis.lib.nsgrid', 'MDAnalysis.lib._cutil', 'MDAnalysis.lib._augment', 'MDAnalysis.lib._transformations', 'MDAnalysis.lib.qcprot', 'MDAnalysis.coordinates.timestep', 'MDAnalysis.analysis.encore.cutils', 'MDAnalysis.analysis.encore.clustering.affinityprop', 'MDAnalysis.analysis.encore.dimensionality_reduction.stochasticproxembed', 'matplotlib', 'numpy', 'tkinter', 'tkinter.ttk', 'tkinter.filedialog', 'tkinter.messagebox']
binaries += collect_dynamic_libs('MDAnalysis')
hiddenimports += collect_submodules('MDAnalysis')


a = Analysis(
    ['desktop_app.py'],
    pathex=[],
    binaries=binaries,
    datas=[('core', 'core'), ('analyzers', 'analyzers')],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='MD-Analyzer-full',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
