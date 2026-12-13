# TinyML Iris Classifier for ESP32

An Iris classifier trains off-device, converts to TensorFlow Lite, and runs its embedded model on an ESP32. The firmware reads four measurements from the serial interface and prints the predicted class.

## What it does

- Trains a small dense classifier for three Iris species using sepal and petal length and width.
- Converts the trained model to TensorFlow Lite and exports it as a C++ header for firmware use.
- Runs inference with TensorFlow Lite Micro on ESP32, applying the corresponding input scaling and showing the predicted class through Serial.
- Includes the PlatformIO build definition and Wokwi project configuration for simulated use.

## Repository contents

- `tools/train_and_convert.py` — Training, conversion, and header generation.
- `include/iris_model.h` — Model bytes compiled into the firmware.
- `src/main.cpp` — Serial input and TensorFlow Lite Micro inference.
- `models/` — Converted model artifacts.
- `platformio.ini` — ESP32 build environment.
- `diagram.json` — Wokwi circuit.
- `wokwi.toml` — Wokwi firmware configuration.

## Run or reproduce

Run `pio run` from the root to build the included model. For simulation, open the repository in a Wokwi-supported environment after building and use its serial console. To retrain, install `requirements.txt` and run `python tools/train_and_convert.py` from the root.

## Notes

The model uses the public Iris dataset. Training and deployment are separate so the firmware can be built with the archived model.
