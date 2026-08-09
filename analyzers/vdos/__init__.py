"""VDOS analyzer plugin."""
from analyzers.vdos.engine import compute_vdos as compute, load_velocity_trajectory
from analyzers.vdos.ui import ANALYZER_META, render_sidebar, render_results, render_summary, build_export_data
