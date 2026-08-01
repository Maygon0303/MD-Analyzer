@echo off
title Build MD-Analyzer
echo ========================================
echo   MD-Analyzer PyInstaller Build
echo ========================================
echo.

set PYTHON=C:\Users\zzc\.conda\envs\mdanalysis-env\python.exe
set BLAS_DIR=C:\Users\zzc\.conda\envs\mdanalysis-env\Library\bin

echo [1/3] Cleaning old build artifacts...
rmdir /s /q build dist 2>nul
del MD-Analyzer.spec 2>nul
del MD-Analyzer.exe 2>nul

echo [2/3] Building exe... (this takes ~2 minutes)
%PYTHON% -m PyInstaller ^
  --onefile --noconsole ^
  --name "MD-Analyzer" ^
  --add-data "core;core" ^
  --add-data "analyzers;analyzers" ^
  --collect-all MDAnalysis ^
  --collect-all scipy ^
  --collect-all numpy ^
  --add-binary "%BLAS_DIR%\libblas.dll;." ^
  --add-binary "%BLAS_DIR%\libcblas.dll;." ^
  --add-binary "%BLAS_DIR%\liblapack.dll;." ^
  --add-binary "%BLAS_DIR%\libiomp5md.dll;." ^
  --add-binary "%BLAS_DIR%\mkl_rt.2.dll;." ^
  --add-binary "%BLAS_DIR%\mkl_core.2.dll;." ^
  --add-binary "%BLAS_DIR%\mkl_def.2.dll;." ^
  --add-binary "%BLAS_DIR%\mkl_avx2.2.dll;." ^
  --add-binary "%BLAS_DIR%\mkl_sequential.2.dll;." ^
  --add-binary "%BLAS_DIR%\mkl_intel_thread.2.dll;." ^
  --hidden-import matplotlib ^
  --hidden-import tkinter ^
  --hidden-import tkinter.ttk ^
  --hidden-import tkinter.filedialog ^
  --hidden-import tkinter.messagebox ^
  desktop_app.py

if %errorlevel% neq 0 (
    echo.
    echo [FAIL] Build failed! Check output above.
    pause
    exit /b 1
)

echo [3/3] Copying exe to project root...
copy /y dist\MD-Analyzer.exe .\MD-Analyzer.exe
rmdir /s /q build
del MD-Analyzer.spec

echo.
echo ========================================
echo   Build complete!
echo   Output: MD-Analyzer.exe
echo ========================================
pause
