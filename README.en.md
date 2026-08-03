# MD-Analyzer

<div align="center">

**🌏 English | [简体中文](README.md)**

</div>

Molecular dynamics (MD) trajectory post-processing toolbox built on [MDAnalysis](https://www.mdanalysis.org/) for analyzing LAMMPS simulation trajectories. It ships as a **Streamlit web app** and a **Tkinter desktop app**.

## Features

- **Density profile**: density distribution along coordinate axes with region filtering
- **Unified region selection**: RDF, MSD, hydrogen bonding, VDOS, PPR, interface interaction energy, etc. support Box / Spherical / Interface region modes for computing on a chosen local region (spectral heat flux is interface-specific)
- **Radial distribution function**: RDF g(r) / coordination number CN(r) (MDAnalysis InterRDF)
- **Mean squared displacement**: MSD and diffusion coefficient
- **Hydrogen-bond analysis**: hydrogen-bond detection + time correlation function C(t) + lifetime fitting
- **Interface interaction energy**: single-point energy calculation via LAMMPS `run 0`
- **Spectral heat flux**: force-velocity cross-spectrum + FFT analysis
- **Vibrational density of states**: VDOS (velocity autocorrelation → VDOS, with K-L divergence and IAR support)
- **Phonon mode participation ratio**: PPR (per-atom VDOS → phonon mode participation ratio)
- **Dual interface**: web app (interactive Plotly charts) and desktop app (tkinter + matplotlib)
- **Plugin architecture**: add a new analyzer by adding a subpackage, without touching `core/` or `app.py`

## Project Structure

```text
MD-Analyzer/
├── app.py                 # Streamlit web app entry (plotly charts)
├── desktop_app.py         # Desktop app (tkinter + matplotlib Agg, standalone exe distribution)
├── launcher.py            # PyWebView launcher (web app in a native window)
├── core/                  # Shared modules
│   ├── state.py           # AppState shared state
│   ├── loader.py          # MDAnalysis file loading + atom type detection
│   ├── density.py         # Density profile calculation
│   ├── selector.py        # Region selection + density chart rendering
│   └── exporter.py        # Data/image export + config save/load
├── analyzers/             # Pluggable analysis modules
│   ├── rdf/               # RDF g(r) / CN(r)
│   ├── msd/               # Mean squared displacement + diffusion coefficient
│   ├── hbond/             # Hydrogen-bond detection + C(t) + lifetime fitting
│   ├── interface_energy/  # Interface interaction energy
│   ├── spectral_heatflux/ # Spectral heat flux
│   ├── vdos/              # Vibrational density of states (VDOS)
│   └── ppr/               # Phonon mode participation ratio (PPR)
├── docs/
│   ├── spec.md            # Design spec
│   ├── plan.md            # Implementation plan
│   └── manual.md          # User manual (Chinese)
├── requirements.txt       # pip dependencies
├── build_exe.bat          # PyInstaller build script (Windows)
└── run.bat                # Development launch script
```

## Quick Start

### Requirements

- Python 3.10+
- Conda recommended for an isolated environment

### Install Dependencies

```bash
conda create -n mdanalysis-env python=3.11
conda activate mdanalysis-env
pip install -r requirements.txt
```

### Run

```bash
# Web app (recommended, visit http://localhost:8501 in your browser)
streamlit run app.py

# Desktop launcher (PyWebView native window)
python launcher.py

# Desktop app (tkinter)
python desktop_app.py
```

### Build EXE (Windows)

Double-click `build_exe.bat`; the output is `MD-Analyzer.exe` (adjust the conda path in the script for your machine).

## Docs

- [User manual](docs/manual.md) (Chinese)
- [Design spec](docs/spec.md)
- [Implementation plan](docs/plan.md)

## Dependencies

`streamlit` · `MDAnalysis` · `plotly` · `numpy` · `kaleido`

## License

This project is licensed under the [MIT License](LICENSE).
