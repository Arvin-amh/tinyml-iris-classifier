import os
import pathlib
import random

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
INCLUDE_DIR = ROOT / "include"
MODELS_DIR.mkdir(exist_ok=True)
INCLUDE_DIR.mkdir(exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

iris = load_iris()
X = iris.data.astype(np.float32)
y = iris.target.astype(np.int64)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
X_test_scaled = scaler.transform(X_test).astype(np.float32)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(4,)),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(3, activation="softmax"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.fit(
    X_train_scaled,
    y_train,
    epochs=180,
    batch_size=8,
    validation_data=(X_test_scaled, y_test),
    verbose=1,
)

loss, accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"Test accuracy: {accuracy:.4f}")

keras_path = MODELS_DIR / "iris_model.keras"
scaler_path = MODELS_DIR / "iris_scaler_params.npz"
tflite_path = MODELS_DIR / "iris_model.tflite"
header_path = INCLUDE_DIR / "iris_model.h"

model.save(keras_path)
np.savez(
    scaler_path,
    mean=scaler.mean_.astype(np.float32),
    scale=scaler.scale_.astype(np.float32),
)

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()
tflite_path.write_bytes(tflite_model)

bytes_per_line = 12
hex_bytes = [f"0x{b:02x}" for b in tflite_model]
lines = []
for i in range(0, len(hex_bytes), bytes_per_line):
    lines.append("  " + ", ".join(hex_bytes[i:i + bytes_per_line]) + ",")

mean_values = ", ".join(f"{v:.8f}f" for v in scaler.mean_.astype(np.float32))
scale_values = ", ".join(f"{v:.8f}f" for v in scaler.scale_.astype(np.float32))

header_text = f"""#ifndef IRIS_MODEL_H
#define IRIS_MODEL_H

#include <cstdint>

const float IRIS_MEAN[4] = {{{mean_values}}};
const float IRIS_SCALE[4] = {{{scale_values}}};

const unsigned char tflite_model_iris[] = {{
{os.linesep.join(lines)}
}};

const unsigned int tflite_model_iris_len = {len(tflite_model)};

#endif
"""

header_path.write_text(header_text, encoding="utf-8")

print("Saved files:")
print(f"- {keras_path.relative_to(ROOT)}")
print(f"- {scaler_path.relative_to(ROOT)}")
print(f"- {tflite_path.relative_to(ROOT)}")
print(f"- {header_path.relative_to(ROOT)}")

samples = np.array([
    [5.1, 3.5, 1.4, 0.2],
    [6.0, 2.2, 4.0, 1.0],
    [6.9, 3.1, 5.4, 2.1],
], dtype=np.float32)
classes = ["setosa", "versicolor", "virginica"]
probs = model.predict(scaler.transform(samples).astype(np.float32), verbose=0)
print("\nPython-side quick test:")
for sample, prob in zip(samples, probs):
    predicted = int(np.argmax(prob))
    print(f"{','.join(str(x) for x in sample)} -> {classes[predicted]} | probabilities={prob}")
