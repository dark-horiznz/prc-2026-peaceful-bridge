import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'common'))
import version_tools as vt
import rebuilds
vt.main('v46', rebuilds.rebuild_v46)
