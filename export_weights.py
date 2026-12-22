"""Export the trained Keras LSTM weights to a plain .npz so the app can run
inference with numpy only (TensorFlow is too large for a Vercel function)."""
import sys
import h5py
import numpy as np
import zipfile
import io

src = sys.argv[1] if len(sys.argv) > 1 else "isl_lstm_model.keras"
dst = sys.argv[2] if len(sys.argv) > 2 else "isl_lstm_weights.npz"

with zipfile.ZipFile(src) as z:
    f = h5py.File(io.BytesIO(z.read("model.weights.h5")), "r")
    g = lambda p: np.asarray(f[p + "/vars"][str(0)])
    out = {}
    for name, path, n in [
        ("lstm1", "layers/lstm/cell", 3),
        ("lstm2", "layers/lstm_1/cell", 3),
        ("bn1", "layers/batch_normalization", 4),
        ("bn2", "layers/batch_normalization_1", 4),
        ("dense1", "layers/dense", 2),
        ("dense2", "layers/dense_1", 2),
    ]:
        for i in range(n):
            out[f"{name}_{i}"] = np.asarray(f[f"{path}/vars/{i}"], dtype=np.float32)
np.savez_compressed(dst, **out)
print("wrote", dst, len(out), "arrays")
