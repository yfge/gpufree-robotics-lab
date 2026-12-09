"""Explicit output locations for offline publication; no Pod credentials needed."""
from pathlib import Path
import os
if not os.environ.get('GPUFREE_EXPORT_ROOT'):
    raise SystemExit('Set GPUFREE_EXPORT_ROOT to the directory containing full/ and final-release-assets/.')
export_root=Path(os.environ['GPUFREE_EXPORT_ROOT']).resolve()
repository=Path(os.environ.get('GPUFREE_REPOSITORY_ROOT',str(Path(__file__).resolve().parents[3]))).resolve()
workspace=Path(os.environ.get('GPUFREE_WORKSPACE_ROOT',str(export_root.parent.parent))).resolve()
