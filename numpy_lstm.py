"""Numpy-only inference for the trained isl_lstm_model.keras network.

Architecture: LSTM(128, seq) -> BatchNorm -> LSTM(128) -> BatchNorm
-> Dense(128, relu) -> Dense(28, softmax). Dropout is inactive at inference.
Weights come from isl_lstm_weights.npz, exported from the trained model by
export_weights.py, so predictions match the original Keras model.
"""
import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _lstm(x, kernel, recurrent, bias, return_sequences):
    batch, steps, _ = x.shape
    units = recurrent.shape[0]
    h = np.zeros((batch, units), dtype=np.float32)
    c = np.zeros((batch, units), dtype=np.float32)
    projected = x @ kernel + bias
    outputs = []
    for t in range(steps):
        z = projected[:, t] + h @ recurrent
        i = _sigmoid(z[:, :units])
        f = _sigmoid(z[:, units:2 * units])
        g = np.tanh(z[:, 2 * units:3 * units])
        o = _sigmoid(z[:, 3 * units:])
        c = f * c + i * g
        h = o * np.tanh(c)
        outputs.append(h)
    return np.stack(outputs, axis=1) if return_sequences else h


def _batch_norm(x, gamma, beta, mean, var, eps=1e-3):
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


class NumpyLSTMModel:
    def __init__(self, weights_path):
        w = np.load(weights_path)
        self.w = {k: w[k] for k in w.files}

    def predict(self, x, verbose=0):
        w = self.w
        x = np.asarray(x, dtype=np.float32)
        x = _lstm(x, w["lstm1_0"], w["lstm1_1"], w["lstm1_2"], True)
        x = _batch_norm(x, w["bn1_0"], w["bn1_1"], w["bn1_2"], w["bn1_3"])
        x = _lstm(x, w["lstm2_0"], w["lstm2_1"], w["lstm2_2"], False)
        x = _batch_norm(x, w["bn2_0"], w["bn2_1"], w["bn2_2"], w["bn2_3"])
        x = np.maximum(x @ w["dense1_0"] + w["dense1_1"], 0.0)
        logits = x @ w["dense2_0"] + w["dense2_1"]
        logits -= logits.max(axis=-1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=-1, keepdims=True)
