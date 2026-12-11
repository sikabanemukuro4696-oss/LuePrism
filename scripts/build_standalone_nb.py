"""Build a completely self-contained Colab notebook with LuePrism source embedded."""

import base64
import io
import json
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_IN = ROOT / "notebooks" / "lueprism_trackA_a100_longctx.ipynb"
NB_OUT = ROOT / "notebooks" / "lueprism_trackA_standalone.ipynb"

skip_dirs = {"models", "external_refs", "__pycache__", ".git", "notebooks"}
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
    for dp, _, fns in os.walk(ROOT):
        parts = set(Path(dp).relative_to(ROOT).parts)
        if parts & skip_dirs:
            continue
        for fn in fns:
            if fn.endswith(".pyc"):
                continue
            full = Path(dp) / fn
            zf.write(full, full.relative_to(ROOT).as_posix())

b64 = base64.b64encode(buf.getvalue()).decode("ascii")
nb = json.loads(NB_IN.read_text(encoding="utf-8"))

nb["cells"][2]["source"] = ["### 1. `LuePrism` を自動展開（ZIP アップロード不要！）"]
nb["cells"][3]["source"] = [
    "import base64, io, os, sys, zipfile\n",
    f'LUEPRISM_ZIP_B64 = "{b64}"\n',
    'EXTRACT_DIR = "/content/LuePrism"\n',
    "os.makedirs(EXTRACT_DIR, exist_ok=True)\n",
    'with zipfile.ZipFile(io.BytesIO(base64.b64decode(LUEPRISM_ZIP_B64)), "r") as zf:\n',
    "    zf.extractall(EXTRACT_DIR)\n",
    "if EXTRACT_DIR not in sys.path:\n",
    "    sys.path.insert(0, EXTRACT_DIR)\n",
    "import lueprism\n",
    "from lueprism.kernels import HAS_TRITON\n",
    'print(f"LuePrism {lueprism.__version__} ready! Triton enabled: {HAS_TRITON}")\n',
]

NB_OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Created standalone notebook: {NB_OUT} ({NB_OUT.stat().st_size:,} bytes)")
