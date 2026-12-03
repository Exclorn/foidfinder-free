"""Runs on Vercel during deploy.

The full model is too big for a 500 MB function, so download it to a temporary
folder, compress its weights to 8-bit, and keep only the compressed copy.
"""
import os
import shutil
import tempfile
import urllib.request

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic

BASE = "https://huggingface.co/KaraKaraWitch/haruka-tagger/resolve/main/"
OUT = "model/haruka-tagger.onnx"


def split_gemm(model):
    """Rewrite Gemm (with fixed weights) as MatMul + Add so it can be compressed."""
    graph = model.graph
    weights = {t.name: t for t in graph.initializer}
    nodes = []
    for node in graph.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        plain = (
            node.op_type == "Gemm"
            and node.input[1] in weights
            and attrs.get("alpha", 1.0) == 1.0
            and attrs.get("beta", 1.0) == 1.0
            and not attrs.get("transA", 0)
        )
        if not plain:
            nodes.append(node)
            continue
        x, w = node.input[0], node.input[1]
        if attrs.get("transB", 0):
            flipped = np.ascontiguousarray(numpy_helper.to_array(weights[w]).T)
            w = w + "_t"
            graph.initializer.append(numpy_helper.from_array(flipped, w))
        has_bias = len(node.input) > 2 and node.input[2]
        mid = node.output[0] + "_mm" if has_bias else node.output[0]
        nodes.append(helper.make_node("MatMul", [x, w], [mid], name=node.output[0] + "_matmul"))
        if has_bias:
            nodes.append(helper.make_node("Add", [mid, node.input[2]], [node.output[0]], name=node.output[0] + "_add"))
        print("Rewrote Gemm", node.name, flush=True)
    del graph.node[:]
    graph.node.extend(nodes)
    # Drop the untransposed copies that nothing uses any more.
    used = {name for n in graph.node for name in n.input}
    keep = [t for t in graph.initializer if t.name in used]
    del graph.initializer[:]
    graph.initializer.extend(keep)
    inputs = [i for i in graph.input if i.name not in weights or i.name in used]
    del graph.input[:]
    graph.input.extend(inputs)
    return model


def main():
    os.makedirs("model", exist_ok=True)
    print("Downloading metadata", flush=True)
    urllib.request.urlretrieve(BASE + "haruka-tagger_metadata.json", "model/haruka-tagger_metadata.json")

    tmp = tempfile.mkdtemp()
    full = os.path.join(tmp, "full.onnx")
    split = os.path.join(tmp, "split.onnx")
    print("Downloading model", flush=True)
    urllib.request.urlretrieve(BASE + "haruka-tagger.onnx", full)

    onnx.save(split_gemm(onnx.load(full)), split)
    os.remove(full)
    print("Compressing", flush=True)
    quantize_dynamic(
        split,
        OUT,
        op_types_to_quantize=["MatMul"],
        per_channel=True,
        weight_type=QuantType.QInt8,
        extra_options={"DefaultTensorType": onnx.TensorProto.FLOAT},
    )
    shutil.rmtree(tmp)

    size = os.path.getsize(OUT) / 1e6
    print(f"Compressed model: {size:.0f} MB", flush=True)
    if size > 320:
        raise SystemExit("Model is still too big for the function. Send this log back.")

    print("Trial run", flush=True)
    sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
    out = sess.run(["logits"], {"images": np.zeros((1, 3, 448, 448), dtype=np.float32)})[0]
    assert np.isfinite(out).all(), "model produced invalid numbers"
    print("Model OK", out.shape, flush=True)


if __name__ == "__main__":
    main()
