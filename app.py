import io
import json
import threading

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, request
from PIL import Image

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
# category: (minimum score, max shown)
SHOW = {"character": (0.35, 10), "copyright": (0.35, 5), "artist": (0.25, 3), "general": (0.35, 30)}

_lock = threading.Lock()
_model = None


def load():
    """Load once per server instance, on the first request."""
    global _model
    with _lock:
        if _model is None:
            with open("model/haruka-tagger_metadata.json", encoding="utf-8") as f:
                meta = json.load(f)
            opts = ort.SessionOptions()
            # Trade a little speed for lower memory use (Hobby has 2 GB).
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            opts.intra_op_num_threads = 1
            # Prepacking keeps extra copies of the weights in memory.
            opts.add_session_config_entry("session.disable_prepacking", "1")
            sess = ort.InferenceSession("model/haruka-tagger.onnx", opts, providers=["CPUExecutionProvider"])
            _model = (sess, meta)
    return _model


def preprocess(img, size):
    img = img.convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    bg.alpha_composite(img)
    img = bg.convert("RGB")
    w, h = img.size
    s = min(size / w, size / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(img.resize((nw, nh), Image.Resampling.BICUBIC), ((size - nw) // 2, (size - nh) // 2))
    arr = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((arr - MEAN) / STD)[None]


@app.post("/api/identify")
def identify():
    file = request.files.get("image")
    if file is None:
        return jsonify(error="No image sent."), 400
    try:
        img = Image.open(io.BytesIO(file.read()))
        img.load()
    except Exception:
        return jsonify(error="That file isn't a readable image."), 400

    stage = "loading the model"
    try:
        print(stage, flush=True)
        sess, meta = load()
        stage = "running the model"
        print(stage, flush=True)
        logits = sess.run(["logits"], {"images": preprocess(img, meta["img_size"])})[0][0]
        stage = "reading the results"
        print(stage, flush=True)
        return jsonify(tags(logits, meta))
    except Exception as e:
        app.logger.exception("Failed while %s", stage)
        return jsonify(error=f"Failed while {stage}: {type(e).__name__}: {str(e)[:300]}"), 500


def tags(logits, meta):
    probs = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))

    found = {c: [] for c in SHOW}
    for i in np.argsort(-probs):
        if probs[i] < 0.15:
            break
        tag = meta["idx_to_tag"][str(int(i))]
        cat = meta["tag_to_category"].get(tag, "general")
        if cat in found:
            cut, limit = SHOW[cat]
            if probs[i] >= cut and len(found[cat]) < limit:
                found[cat].append({"tag": tag, "score": round(float(probs[i]), 3)})
    return found
