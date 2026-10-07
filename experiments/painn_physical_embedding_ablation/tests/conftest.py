from pathlib import Path
import os
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Model-construction tests do not open the training dataset, but the portable
# formal configs deliberately require PLSURFACE_DATA_ROOT.  Give those tests a
# deterministic local root without weakening runtime validation of unset
# environment variables in production commands.
os.environ.setdefault("PLSURFACE_DATA_ROOT", str(PROJECT_ROOT / "data"))
