#include <Arduino.h>
#include "iris_model.h"

#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {
  tflite::MicroErrorReporter micro_error_reporter;
  tflite::ErrorReporter* error_reporter = &micro_error_reporter;
  const tflite::Model* model = nullptr;
  tflite::MicroInterpreter* interpreter = nullptr;
  TfLiteTensor* input = nullptr;
  TfLiteTensor* output = nullptr;

  constexpr int kTensorArenaSize = 32 * 1024;
  uint8_t tensor_arena[kTensorArenaSize];

  const char* class_names[] = {"setosa", "versicolor", "virginica"};
}

bool parseInput(const String& line, float values[4]) {
  int start = 0;
  for (int i = 0; i < 4; i++) {
    int comma = line.indexOf(',', start);
    String token;

    if (i < 3) {
      if (comma == -1) return false;
      token = line.substring(start, comma);
      start = comma + 1;
    } else {
      token = line.substring(start);
      if (token.indexOf(',') != -1) return false;
    }

    token.trim();
    if (token.length() == 0) return false;
    values[i] = token.toFloat();
  }

  return true;
}

int argmax3(const float probs[3]) {
  int best = 0;
  if (probs[1] > probs[best]) best = 1;
  if (probs[2] > probs[best]) best = 2;
  return best;
}

void printIntro(Stream& io) {
  io.println();
  io.println("TinyML Iris Classification on ESP32");
  io.println();
  io.println("Enter Iris features like this:");
  io.println("5.1,3.5,1.4,0.2");
}

void setup() {
  Serial.begin(115200);
  Serial1.begin(115200, SERIAL_8N1, 16, 17);

  delay(1000);

  Serial1.println("BOOT OK");
  Serial1.println("Serial1 started on GPIO16/GPIO17");

  model = tflite::GetModel(tflite_model_iris);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial1.print("Model schema version mismatch. Model: ");
    Serial1.print(model->version());
    Serial1.print(" Expected: ");
    Serial1.println(TFLITE_SCHEMA_VERSION);
    while (true) delay(1000);
  }

  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter static_interpreter(
    model,
    resolver,
    tensor_arena,
    kTensorArenaSize,
    error_reporter
  );
  interpreter = &static_interpreter;

  TfLiteStatus allocate_status = interpreter->AllocateTensors();
  if (allocate_status != kTfLiteOk) {
    Serial1.println("AllocateTensors failed.");
    while (true) delay(1000);
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

  Serial1.println("Model loaded successfully.");
  Serial1.print("Input tensor type: ");
  Serial1.println(input->type);
  Serial1.print("Output tensor type: ");
  Serial1.println(output->type);

  printIntro(Serial1);
}

void loop() {
  if (!Serial1.available()) {
    delay(10);
    return;
  }

  String line = Serial1.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return;

  float raw[4];
  if (!parseInput(line, raw)) {
    Serial1.println("Invalid input format. Use: 5.1,3.5,1.4,0.2");
    return;
  }

  Serial1.print("Received: ");
  Serial1.println(line);
  Serial1.println("-------------------------");
  Serial1.print("Raw input: ");
  for (int i = 0; i < 4; i++) {
    Serial1.print(raw[i], 4);
    if (i < 3) Serial1.print(", ");
  }
  Serial1.println();

  for (int i = 0; i < 4; i++) {
    input->data.f[i] = (raw[i] - IRIS_MEAN[i]) / IRIS_SCALE[i];
  }

  TfLiteStatus invoke_status = interpreter->Invoke();
  if (invoke_status != kTfLiteOk) {
    Serial1.println("Invoke failed.");
    return;
  }

  float probs[3] = {
    output->data.f[0],
    output->data.f[1],
    output->data.f[2]
  };

  int predicted = argmax3(probs);

  Serial1.print("Probabilities: setosa=");
  Serial1.print(probs[0], 4);
  Serial1.print(", versicolor=");
  Serial1.print(probs[1], 4);
  Serial1.print(", virginica=");
  Serial1.println(probs[2], 4);

  Serial1.print("Predicted class: ");
  Serial1.println(class_names[predicted]);
  Serial1.println("-------------------------");
  Serial1.println();
  Serial1.println("Enter another sample:");
}
