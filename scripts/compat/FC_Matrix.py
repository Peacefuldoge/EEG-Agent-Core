"""Legacy-friendly FC matrix entrypoint. Usage: python scripts/compat/FC_Matrix.py --input-file x.npz --output-dir figures"""
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from eeg_visualization import main

if __name__ == '__main__':
    main(preset_plots='fc_heatmap')
