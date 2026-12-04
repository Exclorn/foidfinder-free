import io
import threading

import numpy as np
from flask import Flask, jsonify, request
from PIL import Image

from engine import Haruka

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024
# Same selection rules as foidfinder.
IDENTITY = {"character", "copyright", "artist"}
LIMIT = {"year": 2}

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
    """Tags over the category threshold, plus up to 3 near misses for names."""
    tags, candidates, rating = {}, {}, None
    for i in np.argsort(-probs, kind="stable"):
        cat = model.categories[i]
        item = {"tag": model.tags[i], "score": round(float(probs[i]), 4)}
        if cat == "rating":
            rating = rating or item
            continue
        accepted = tags.setdefault(cat, [])
        if probs[i] >= np.float32(model.thresholds[cat]):
            if len(accepted) < LIMIT.get(cat, len(probs)):
                accepted.append(item)
        elif cat in IDENTITY and probs[i] >= np.float32(0.05):
            near = candidates.setdefault(cat, [])
            if len(near) < 3:
                near.append(item)
    return {"tags": tags, "candidates": candidates, "rating": rating}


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
