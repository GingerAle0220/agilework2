#include <Arduino.h>
#include <EEPROM.h>
#include <limits.h>
#include <string.h>
#include <stdlib.h>
#include "model_parameters_100.h"

constexpr size_t NN_INPUT_SIZE = 3;
constexpr size_t NN_HIDDEN_SIZE1 = sizeof(bias_1) / sizeof(bias_1[0]);
constexpr size_t NN_HIDDEN_SIZE2 = sizeof(bias_2) / sizeof(bias_2[0]);
constexpr size_t NN_OUTPUT_SIZE = 3;

static_assert(sizeof(bias_3) / sizeof(bias_3[0]) == NN_OUTPUT_SIZE, "bias_3 must have 3 elements");
static_assert(sizeof(weight_1) / sizeof(weight_1[0]) == NN_HIDDEN_SIZE1 * NN_INPUT_SIZE, "weight_1 size mismatch");
static_assert(sizeof(row_ptr) / sizeof(row_ptr[0]) == NN_HIDDEN_SIZE2 + 1, "row_ptr size mismatch");
static_assert(sizeof(values) / sizeof(values[0]) == sizeof(col_idx) / sizeof(col_idx[0]), "CSR size mismatch");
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

struct SavedCalibration {
    uint32_t tag;
    float values[6];
    uint32_t checksum;
};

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
    if (height <= 0 || width <= 0 || (size_t)height > SIZE_MAX / 3 / (size_t)width) {
        Serial.println("画像サイズが大きすぎます。");
        return false;
    }
    size_t pixels = (size_t)height * width;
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
        for (uint16_t k = row_ptr[i]; k < row_ptr[i + 1]; k++) {
            sum += values[k] * layer1[col_idx[k]];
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
    Serial.println("画像を保存したらシリアルにRESETを入力してください。校正値を維持して次の画像を測定できます。");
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
                Serial.println("=== キャリブレーション完了：確認後SAVEで保存 ===");
                Serial.println("NN補正後のRGBをD3で記録できます。");
                Serial.println("D4で直前の記録を取り消せます。");
                printNextPosition();
            }
        }
    }
}

constexpr uint32_t calibrationTag = 0x43535201;
constexpr int calibrationAddress = 0;

uint32_t calibrationChecksum(const SavedCalibration &saved) {
    const uint8_t *bytes = reinterpret_cast<const uint8_t *>(saved.values);
    uint32_t checksum = saved.tag;
    for (size_t i = 0; i < sizeof(saved.values); ++i) {
        checksum = (checksum ^ bytes[i]) * 16777619UL;
    }
    return checksum;
}

bool validCalibration(const SavedCalibration &saved) {
    if (saved.tag != calibrationTag || saved.checksum != calibrationChecksum(saved)) return false;
    for (size_t i = 0; i < 3; ++i) {
        float black = saved.values[i];
        float span = saved.values[i + 3];
        if (!(black >= 0.0f && span > 0.0f && black + span <= 1023.001f)) return false;
    }
    return true;
}

void applyCalibration(const SavedCalibration &saved) {
    r_min = saved.values[0];
    g_min = saved.values[1];
    b_min = saved.values[2];
    r_max = saved.values[3];
    g_max = saved.values[4];
    b_max = saved.values[5];
    calibrationComplete = true;
}

void printCalibration(const SavedCalibration &saved) {
    Serial.print("RESTORE ");
    for (size_t i = 0; i < 6; ++i) {
        if (i > 0) Serial.print(',');
        Serial.print(saved.values[i], 9);
    }
    Serial.println();
}

bool saveCalibration(SavedCalibration &saved) {
    saved.checksum = calibrationChecksum(saved);
    if (!validCalibration(saved)) {
        Serial.println("校正値が無効です。保存していません。");
        return false;
    }
    EEPROM.put(calibrationAddress, saved);
    SavedCalibration check;
    EEPROM.get(calibrationAddress, check);
    if (!validCalibration(check) || check.checksum != saved.checksum) {
        Serial.println("校正値を保存できませんでした。");
        return false;
    }
    Serial.println("校正値を保存しました。次の1行を控えると復元できます。");
    printCalibration(check);
    return true;
}

void resetMeasurement() {
    free(array);
    array = NULL;
    N = M = 0;
    currentPixel = totalPixels = 0;
    imageComplete = false;
    inputButton.pending = calibrationButton.pending = undoButton.pending = false;
    allLedOff();
    Serial.println("画像サイズを 横.縦 の形式で入力してください（例: 3.3, 8.8）:");
}

void handleSerialCommand(const char *command) {
    if (strcmp(command, "RESET") == 0) {
        resetMeasurement();
        return;
    }
    if (strcmp(command, "00") == 0) {
        uint32_t cleared = 0;
        EEPROM.put(calibrationAddress, cleared);
        EEPROM.get(calibrationAddress, cleared);
        if (cleared != 0) {
            Serial.println("保存値の削除に失敗しました。");
            return;
        }
        resetCalibration();
        Serial.println("保存した校正値を削除しました。");
        resetMeasurement();
        return;
    }
    if (strcmp(command, "SAVE") == 0) {
        if (!calibrationComplete) {
            Serial.println("キャリブレーションを完了してからSAVEしてください。");
            return;
        }
        SavedCalibration saved = {calibrationTag, {r_min, g_min, b_min, r_max, g_max, b_max}, 0};
        saveCalibration(saved);
        return;
    }
    if (strcmp(command, "COPY") == 0) {
        SavedCalibration saved;
        EEPROM.get(calibrationAddress, saved);
        if (validCalibration(saved)) printCalibration(saved);
        else Serial.println("保存済みの校正値がありません。");
        return;
    }
    if (strncmp(command, "RESTORE ", 8) == 0) {
        SavedCalibration saved = {calibrationTag, {}, 0};
        const char *input = command + 8;
        for (size_t i = 0; i < 6; ++i) {
            char *end;
            saved.values[i] = strtof(input, &end);
            if (end == input || *end != (i < 5 ? ',' : '\0')) {
                Serial.println("COPYで表示したRESTOREの行を貼り付けてください。");
                return;
            }
            input = end + (i < 5);
        }
        if (saveCalibration(saved)) {
            applyCalibration(saved);
            resetMeasurement();
        }
        return;
    }

    char *end;
    long width = strtol(command, &end, 10);
    if (end == command || *end != '.') {
        Serial.println("サイズ（例: 3.3）または SAVE / COPY / RESTORE / 00 / RESET を入力してください。");
        return;
    }
    const char *heightText = end + 1;
    long height = strtol(heightText, &end, 10);
    if (end == heightText || *end != '\0' || width <= 0 || height <= 0 ||
        width > INT_MAX || height > INT_MAX) {
        Serial.println("幅と高さを正の整数で入力してください。");
        return;
    }
    if (array != NULL) {
        Serial.println("次の画像を測定するにはRESETを入力してください。");
        return;
    }
    if (!allocateImage(height, width)) return;
    N = height;
    M = width;
    Serial.print("画像サイズ: ");
    Serial.print(M);
    Serial.print(" x ");
    Serial.println(N);
    if (calibrationComplete) {
        Serial.println("保存済みまたは現在の校正値で測定します。");
        printNextPosition();
    } else if (pushed < 3) {
        Serial.println("黒を置いてD2で黒基準を合計3回取得してください。");
    } else {
        Serial.println("白を置いてD2で白基準を合計3回取得してください。");
    }
}

void pollSerial() {
    static char line[128];
    static size_t length = 0;
    static bool overflow = false;
    while (Serial.available() > 0) {
        char ch = Serial.read();
        if (ch == '\n' || ch == '\r') {
            if (overflow) Serial.println("入力が長すぎます。");
            else if (length > 0) {
                line[length] = '\0';
                handleSerialCommand(line);
            }
            length = 0;
            overflow = false;
        } else if (!overflow) {
            if (length < sizeof(line) - 1) line[length++] = ch;
            else overflow = true;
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
    Serial.println("SAVE：校正値保存 / COPY：復元用の行を表示 / 00：校正値削除 / RESET：次の画像");
    SavedCalibration saved;
    EEPROM.get(calibrationAddress, saved);
    if (validCalibration(saved)) {
        applyCalibration(saved);
        Serial.println("保存済みの校正値を読み込みました。");
        printCalibration(saved);
    }
    resetMeasurement();
}

void loop() {
    pollSerial();
    if (array == NULL) {
        delay(1);
        return;
    }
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
