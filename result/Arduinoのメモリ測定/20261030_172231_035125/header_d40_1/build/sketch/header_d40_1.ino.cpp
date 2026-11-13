#line 1 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
#include <Arduino.h>
#include <stdlib.h>
#include "model_parameters.h"

// ヘッダは既存NN版と同じ，出力ニューロン順の一次元配列を使用する．
constexpr size_t NN_INPUT_SIZE = 3;
constexpr size_t NN_HIDDEN_SIZE1 = sizeof(bias_1) / sizeof(bias_1[0]);
constexpr size_t NN_HIDDEN_SIZE2 = sizeof(bias_2) / sizeof(bias_2[0]);
constexpr size_t NN_OUTPUT_SIZE = 3;

static_assert(sizeof(bias_3) / sizeof(bias_3[0]) == NN_OUTPUT_SIZE, "bias_3 must have 3 elements");
static_assert(sizeof(weight_1) / sizeof(weight_1[0]) == NN_HIDDEN_SIZE1 * NN_INPUT_SIZE, "weight_1 size mismatch");
static_assert(sizeof(weight_2) / sizeof(weight_2[0]) == NN_HIDDEN_SIZE2 * NN_HIDDEN_SIZE1, "weight_2 size mismatch");
static_assert(sizeof(weight_3) / sizeof(weight_3[0]) == NN_OUTPUT_SIZE * NN_HIDDEN_SIZE2, "weight_3 size mismatch");

#define RgbFlashDelay 50

#define DEBOUNCE_MS 40

#define PIN_IN A0
#define led_r_pin 8
#define led_g_pin 6
#define led_b_pin 7

#define buttonInputPin 3
#define buttonMinMaxPin 2
#define buttonUndoPin 4

struct ButtonState {
    uint8_t pin;
    bool stableState;
    bool lastRawState;
    unsigned long lastChangeTime;
    bool pending;
};

ButtonState inputButton = {buttonInputPin, HIGH, HIGH, 0, false};

ButtonState calibrationButton = {buttonMinMaxPin, HIGH, HIGH, 0, false};

ButtonState undoButton = {buttonUndoPin, HIGH, HIGH, 0, false};

#line 43 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
bool buttonPressed(ButtonState &button);
#line 62 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
void pollButtons();
#line 68 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
bool takePress(ButtonState &button);
#line 74 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
void waitForLed();
#line 117 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
bool allocateImage(int height, int width);
#line 136 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
void allLedOff();
#line 142 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
void readRGB();
#line 158 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
float clamp01(float value);
#line 165 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
void predict(const float input[3], float output[3]);
#line 191 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
void readAndProcess();
#line 207 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
void printNextPosition();
#line 224 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
void printPPM();
#line 253 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
void recordPixel();
#line 283 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
void undoPixel();
#line 313 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
void resetCalibration();
#line 324 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
void processCalibration();
#line 389 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
void setup();
#line 448 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
void loop();
#line 43 "/Users/hirookahana/アジャイルワーク2/3周目/train_python/result/MOE3HeaderCompile/20261030_172231_035125/header_d40_1/header_d40_1.ino"
bool buttonPressed(ButtonState &button) {
    bool rawState = digitalRead(button.pin);
    unsigned long now = millis();
    if (rawState != button.lastRawState) {
        button.lastRawState = rawState;
        button.lastChangeTime = now;
    }
    if ((now - button.lastChangeTime) >= DEBOUNCE_MS) {
        if (button.stableState != rawState) {
            button.stableState = rawState;
            if (rawState == LOW) {
                return true;
            }
        }
    }
    return false;
}

// LEDの点灯待ち中も押下を保持し，短いボタン操作を取りこぼさない．
void pollButtons() {
    if (buttonPressed(inputButton)) inputButton.pending = true;
    if (buttonPressed(calibrationButton)) calibrationButton.pending = true;
    if (buttonPressed(undoButton)) undoButton.pending = true;
}

bool takePress(ButtonState &button) {
    bool pressed = button.pending;
    button.pending = false;
    return pressed;
}

void waitForLed() {
    unsigned long started = millis();
    while (millis() - started < RgbFlashDelay) {
        pollButtons();
        delay(1);
    }
}

float rgb[3] = {0, 0, 0};

float r_min = 0;
float g_min = 0;
float b_min = 0;

float r_max = 512;
float g_max = 512;
float b_max = 512;

float RGBInput[3] = {0, 0, 0};
float RGBOutput[3] = {0, 0, 0};

int N = 0;
int M = 0;

uint8_t *array = NULL;

size_t currentPixel = 0;
size_t totalPixels = 0;

bool imageComplete = false;

int pushed = 0;

float black_r_sum = 0;
float black_g_sum = 0;
float black_b_sum = 0;

float white_r_sum = 0;
float white_g_sum = 0;
float white_b_sum = 0;

bool calibrationComplete = false;

bool allocateImage(int height, int width) {
    size_t pixels = (size_t)height * width;
    if (pixels == 0 ||
        pixels > SIZE_MAX / 3) {
        Serial.println("画像サイズが大きすぎます。");
        return false;
    }
    size_t bytes = pixels * 3;
    array = (uint8_t *)calloc(bytes, sizeof(uint8_t));
    if (array == NULL) {
        Serial.println("メモリ確保失敗");
        return false;
    }
    totalPixels = pixels;
    currentPixel = 0;
    imageComplete = false;
    return true;
}

void allLedOff() {
    digitalWrite(led_r_pin, LOW);
    digitalWrite(led_g_pin, LOW);
    digitalWrite(led_b_pin, LOW);
}

void readRGB() {
    allLedOff();
    digitalWrite(led_r_pin, HIGH);
    waitForLed();
    rgb[0] = analogRead(PIN_IN);
    allLedOff();
    digitalWrite(led_g_pin, HIGH);
    waitForLed();
    rgb[1] = analogRead(PIN_IN);
    allLedOff();
    digitalWrite(led_b_pin, HIGH);
    waitForLed();
    rgb[2] = analogRead(PIN_IN);
    allLedOff();
}

float clamp01(float value) {
    if (value < 0.0f) return 0.0f;
    if (value > 1.0f) return 1.0f;
    return value;
}

// 隠れ層はReLU，出力層は線形．次元数はヘッダのバイアス配列から取得する．
void predict(const float input[3], float output[3]) {
    float layer1[NN_HIDDEN_SIZE1];
    float layer2[NN_HIDDEN_SIZE2];
    for (size_t i = 0; i < NN_HIDDEN_SIZE1; i++) {
        float sum = bias_1[i];
        for (size_t j = 0; j < NN_INPUT_SIZE; j++) {
            sum += weight_1[i * NN_INPUT_SIZE + j] * input[j];
        }
        layer1[i] = (sum > 0.0f) ? sum : 0.0f;
    }
    for (size_t i = 0; i < NN_HIDDEN_SIZE2; i++) {
        float sum = bias_2[i];
        for (size_t j = 0; j < NN_HIDDEN_SIZE1; j++) {
            sum += weight_2[i * NN_HIDDEN_SIZE1 + j] * layer1[j];
        }
        layer2[i] = (sum > 0.0f) ? sum : 0.0f;
    }
    for (size_t i = 0; i < NN_OUTPUT_SIZE; i++) {
        float sum = bias_3[i];
        for (size_t j = 0; j < NN_HIDDEN_SIZE2; j++) {
            sum += weight_3[i * NN_HIDDEN_SIZE2 + j] * layer2[j];
        }
        output[i] = sum;
    }
}

void readAndProcess() {
    readRGB();
    if (!calibrationComplete) {
        Serial.println("RAW R:" + String(rgb[0]) + " G:" + String(rgb[1]) + " B:" + String(rgb[2]));
        return;
    }
    RGBInput[0] = clamp01((rgb[0] - r_min) / r_max);
    RGBInput[1] = clamp01((rgb[1] - g_min) / g_max);
    RGBInput[2] = clamp01((rgb[2] - b_min) / b_max);
    predict(RGBInput, RGBOutput);
    for (size_t i = 0; i < NN_OUTPUT_SIZE; i++) {
        RGBOutput[i] = clamp01(RGBOutput[i]) * 255.0f;
    }
    Serial.println("Red:" + String((int)RGBOutput[0]) + ", Green:" + String((int)RGBOutput[1]) + ", Blue:" + String((int)RGBOutput[2]));
}

void printNextPosition() {
    if (totalPixels == 0) {
        return;
    }
    if (currentPixel >= totalPixels) {
        Serial.println("すべての画素を測定済みです。");
        return;
    }
    int row = currentPixel / M + 1;
    int col = currentPixel % M + 1;
    Serial.println();
    Serial.println("------------------------------");
    Serial.println("次の測定位置：" + String(row) + "行目 " + String(col) + "列目");
    Serial.println("進捗：" + String((unsigned long)currentPixel) + "/" + String((unsigned long)totalPixels));
    Serial.println("------------------------------");
}

void printPPM() {
    Serial.println();
    Serial.println("画像の読み取りが完了しました。");
    Serial.println("以下のテキストを画像ファイル（.ppm）に貼り付けてください。");
    Serial.println("--------------------------------------------------");
    Serial.println("P3");
    Serial.println(String(M) + " " + String(N));
    Serial.println("255");
    for (int row = 0; row < N; row++) {
        for (int col = 0; col < M; col++) {
            size_t index = ((size_t)row * M + col) * 3;
            Serial.print(array[index]);
            Serial.print(" ");
            Serial.print(array[index + 1]);
            Serial.print(" ");
            Serial.print(array[index + 2]);
            if (col < M - 1) {
                Serial.print(" ");
            }
        }
        Serial.println();
    }
    Serial.println("--------------------------------------------------");
    Serial.println();
    Serial.println("D4：最後の画素を取り消して再測定");
    Serial.println("D3：全画素測定済みのため記録不可");
    Serial.println("画像を保存したらRESETで最初から開始できます。");
}

void recordPixel() {
    if (!calibrationComplete) {
        Serial.println("キャリブレーションが完了していません。");
        return;
    }
    if (array == NULL) {
        Serial.println("画像配列が確保されていません。");
        return;
    }
    if (currentPixel >= totalPixels) {
        Serial.println("全画素を測定済みです。D4で巻き戻すことができます。");
        return;
    }
    size_t index = currentPixel * 3;
    array[index] = (uint8_t)RGBOutput[0];
    array[index + 1] = (uint8_t)RGBOutput[1];
    array[index + 2] = (uint8_t)RGBOutput[2];
    int row = currentPixel / M + 1;
    int col = currentPixel % M + 1;
    Serial.println();
    Serial.println("【記録完了】" + String(row) + "行目 " + String(col) + "列目");
    currentPixel++;
    if (currentPixel >= totalPixels) {
        imageComplete = true;
        printPPM();
    } else {
        printNextPosition();
    }
}

void undoPixel() {
    if (!calibrationComplete) {
        Serial.println("キャリブレーション中は巻き戻しできません。");
        return;
    }
    if (array == NULL || totalPixels == 0) {
        Serial.println("画像データがありません。");
        return;
    }
    if (currentPixel == 0) {
        Serial.println();
        Serial.println("【巻き戻し不可】まだ記録した画素がありません。");
        printNextPosition();
        return;
    }
    currentPixel--;
    size_t index = currentPixel * 3;
    array[index] = 0;
    array[index + 1] = 0;
    array[index + 2] = 0;
    imageComplete = false;
    int row = currentPixel / M + 1;
    int col = currentPixel % M + 1;
    Serial.println();
    Serial.println("=== 記録の巻き戻し ===");
    Serial.println(String(row) + "行目 " + String(col) + "列目 の記録を取り消しました。");
    Serial.println("同じ位置を再測定してください。");
    printNextPosition();
}

void resetCalibration() {
    pushed = 0;
    black_r_sum = 0;
    black_g_sum = 0;
    black_b_sum = 0;
    white_r_sum = 0;
    white_g_sum = 0;
    white_b_sum = 0;
    calibrationComplete = false;
}

void processCalibration() {
    if (calibrationComplete) {
        Serial.println("キャリブレーションは既に完了しています。");
        return;
    }
    Serial.println();
    Serial.println("=== RAW VALUE ===");
    Serial.println("R:" + String(rgb[0]) + " G:" + String(rgb[1]) + " B:" + String(rgb[2]));
    if (pushed < 3) {
        black_r_sum += rgb[0];
        black_g_sum += rgb[1];
        black_b_sum += rgb[2];
        pushed++;
        Serial.println("黒基準 " + String(pushed) + "/3 を取得");
        if (pushed == 3) {
            r_min = black_r_sum / 3.0f;
            g_min = black_g_sum / 3.0f;
            b_min = black_b_sum / 3.0f;
            Serial.println();
            Serial.println("黒基準の3回平均を登録しました。");
            Serial.println("R:" + String(r_min) + " G:" + String(g_min) + " B:" + String(b_min));
            Serial.println();
            Serial.println("次に白を置いてD2を3回押してください。");
        }
        return;
    }
    if (pushed < 6) {
        white_r_sum += rgb[0];
        white_g_sum += rgb[1];
        white_b_sum += rgb[2];
        pushed++;
        Serial.println("白基準 " + String(pushed - 3) + "/3 を取得");
        if (pushed == 6) {
            float white_r_average = white_r_sum / 3.0f;
            float white_g_average = white_g_sum / 3.0f;
            float white_b_average = white_b_sum / 3.0f;
            Serial.println();
            Serial.println("白基準の3回平均:");
            Serial.println("R:" + String(white_r_average) + " G:" + String(white_g_average) + " B:" + String(white_b_average));
            r_max = white_r_average - r_min;
            g_max = white_g_average - g_min;
            b_max = white_b_average - b_min;
            Serial.println();
            Serial.println("黒～白の差:");
            Serial.println("R:" + String(r_max) + " G:" + String(g_max) + " B:" + String(b_max));
            if (r_max <= 0 ||
                g_max <= 0 ||
                b_max <= 0) {
                Serial.println();
                Serial.println("=== キャリブレーション失敗 ===");
                Serial.println("白基準が黒基準より大きいか確認してください。");
                resetCalibration();
                Serial.println("黒からやり直してください。");
            } else {
                calibrationComplete = true;
                Serial.println();
                Serial.println("=== キャリブレーション完了 ===");
                Serial.println("NN補正後のRGBをD3で記録できます。");
                Serial.println("D4で直前の記録を取り消せます。");
                printNextPosition();
            }
        }
    }
}

void setup() {
    Serial.begin(9600);
    pinMode(led_r_pin, OUTPUT);
    pinMode(led_g_pin, OUTPUT);
    pinMode(led_b_pin, OUTPUT);
    allLedOff();
    pinMode(buttonInputPin, INPUT_PULLUP);
    pinMode(buttonMinMaxPin, INPUT_PULLUP);
    pinMode(buttonUndoPin, INPUT_PULLUP);
    analogReadResolution(10);
    inputButton.stableState = digitalRead(buttonInputPin);
    inputButton.lastRawState = inputButton.stableState;
    calibrationButton.stableState = digitalRead(buttonMinMaxPin);
    calibrationButton.lastRawState = calibrationButton.stableState;
    undoButton.stableState = digitalRead(buttonUndoPin);
    undoButton.lastRawState = undoButton.stableState;
    delay(500);
    Serial.println();
    Serial.println("=== RGBカラーセンサー（NN補正・ボタン3個） ===");
    Serial.println("D2：キャリブレーション");
    Serial.println("D3：表示中の画素を記録");
    Serial.println("D4：直前の画素を取り消す");
    Serial.println();
    while (true) {
        Serial.println("画像サイズを 横.縦 の形式で入力してください（例: 3.3, 6.4）:");
        while (Serial.available() == 0) {
            delay(10);
        }
        String sizeInput = Serial.readStringUntil('\n');
        sizeInput.trim();
        int dotPosition = sizeInput.indexOf('.');
        if (dotPosition == -1) {
            Serial.println("入力形式が正しくありません。例: 3.3");
            continue;
        }
        int width = sizeInput.substring(0, dotPosition).toInt();
        int height = sizeInput.substring(dotPosition + 1).toInt();
        if (width <= 0 || height <= 0) {
            Serial.println("幅と高さは1以上にしてください。");
            continue;
        }
        if (!allocateImage(height, width)) {
            Serial.println("画像サイズを小さくして再入力してください。");
            continue;
        }
        N = height;
        M = width;
        Serial.println();
        Serial.println("Width: " + String(M));
        Serial.println("Height: " + String(N));
        Serial.println("Total pixels: " + String((unsigned long)totalPixels));
        break;
    }
    resetCalibration();
    Serial.println();
    Serial.println("=== キャリブレーション開始 ===");
    Serial.println("黒を置いてD2を3回押してください。");
}

void loop() {
    pollButtons();
    // PPM出力後は表示を止め，D4で取り消したときに連続測定を再開する．
    if (!imageComplete) readAndProcess();
    bool undoPressed = takePress(undoButton);
    bool calibrationPressed = takePress(calibrationButton);
    bool inputPressed = takePress(inputButton);
    if (undoPressed) {
        undoPixel();
    } else if (calibrationPressed) {
        processCalibration();
    } else if (inputPressed) {
        recordPixel();
    }
    delay(1);
}

