"""Runs on Vercel during deploy: downloads foidfinder's compressed weights (about 190 MB)."""
import os
import urllib.request

# Same pinned revision foidfinder uses.
BASE = "https://huggingface.co/alpindale/haruka-compressed/resolve/c5fcbcb89b69a9a2453bc8825e3d8e0cb45dee4b/"

os.makedirs("model", exist_ok=True)
for name in ("config.json", "model.safetensors"):
    print("Downloading", name, flush=True)
    urllib.request.urlretrieve(BASE + name, os.path.join("model", name))
    print(name, os.path.getsize(os.path.join("model", name)), "bytes", flush=True)

# Trial run, so a broken engine fails the deploy instead of the first upload.
import numpy as np
from PIL import Image

from engine import Haruka

probs = Haruka("model")(Image.new("RGB", (448, 448), "white"))
assert np.isfinite(probs).all(), "engine produced invalid numbers"
print("Engine OK,", probs.size, "tags", flush=True)
