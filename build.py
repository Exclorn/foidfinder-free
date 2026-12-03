"""Runs on Vercel during deploy: puts the model inside the app."""
import os
import urllib.request

BASE = "https://huggingface.co/KaraKaraWitch/haruka-tagger/resolve/main/"
os.makedirs("model", exist_ok=True)
for name in ("haruka-tagger.onnx", "haruka-tagger_metadata.json"):
    print("Downloading", name, flush=True)
    urllib.request.urlretrieve(BASE + name, os.path.join("model", name))
    print(name, os.path.getsize(os.path.join("model", name)), "bytes", flush=True)
