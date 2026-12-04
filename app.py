import io
import threading

import numpy as np
from flask import Flask, jsonify, request
from PIL import Image

from engine import Haruka

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024
# category: most tags shown
SHOW = {"character": 10, "copyright": 5, "artist": 3, "general": 30}

_lock = threading.Lock()
_model = None


def load():
    """Load once per server instance, on the first request."""
    global _model
    with _lock:
        if _model is None:
            _model = Haruka("model")
    return _model


def pick(probs, model):
    """foidfinder's rule: tags over the category threshold, else up to 3 candidates."""
    found = {c: [] for c in SHOW}
    guesses = {c: [] for c in SHOW}
    for i in np.argsort(-probs, kind="stable"):
        p = float(probs[i])
        if p < 0.05:
            break
        cat = model.categories[i]
        if cat not in SHOW:
            continue
        item = {"tag": model.tags[i], "score": round(p, 3)}
        if probs[i] >= np.float32(model.thresholds[cat]):
            if len(found[cat]) < SHOW[cat]:
                found[cat].append(item)
        elif cat != "general" and len(guesses[cat]) < 3:
            guesses[cat].append(item)
    return {c: found[c] or [dict(g, guess=True) for g in guesses[c]] for c in SHOW}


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
        model = load()
        stage = "running the model"
        print(stage, flush=True)
        return jsonify(pick(model(img), model))
    except Exception as e:
        app.logger.exception("Failed while %s", stage)
        return jsonify(error=f"Failed while {stage}: {type(e).__name__}: {str(e)[:300]}"), 500
