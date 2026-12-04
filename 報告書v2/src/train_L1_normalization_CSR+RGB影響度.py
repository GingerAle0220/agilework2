# !pip install torch numpy matplotlib

import cv2
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
# %matplotlib inline

# %pip install torch numpy matplotlib opencv-python

import cv2
import numpy as np

file_paths = [
    "result/キャリブレーションのみ/3.3-1.ppm",
    "result/キャリブレーションのみ/6.4-1.ppm",
]

X_list = []

for file_path in file_paths:
    img = cv2.imread(file_path, cv2.IMREAD_COLOR_RGB)

    if img is None:
        raise FileNotFoundError(
            f"画像を読み込めませんでした: {file_path}"
        )

    # 0～255 → 0.0～1.0
    X_img = (img.reshape(-1, 3) / 255.0).astype(np.float32)

    X_list.append(X_img)

# 複数画像を1つの配列に連結
X = np.concatenate(X_list, axis=0)

# そのままコピペできる形式で出力
print("X = np.array([")

for i, rgb in enumerate(X):
    comma = "," if i < len(X) - 1 else ""

    print(
        f"    [{rgb[0]:.2f}, {rgb[1]:.2f}, {rgb[2]:.2f}]{comma}"
    )

print("], dtype=np.float32)")

# 推論データ
X = np.array([
    [0.80, 0.08, 0.13],
    [0.32, 0.49, 0.22],
    [0.18, 0.13, 0.40],
    [0.96, 0.90, 0.21],
    [0.35, 0.67, 0.77],
    [0.52, 0.13, 0.35],
    [0.05, 0.08, 0.08],
    [0.31, 0.27, 0.33],
    [0.93, 1.00, 0.99],
    [0.28, 0.16, 0.16],
    [0.51, 0.36, 0.29],
    [0.19, 0.32, 0.42],
    [0.19, 0.25, 0.17],
    [0.28, 0.34, 0.44],
    [0.28, 0.69, 0.54],
    [0.79, 0.26, 0.19],
    [0.22, 0.14, 0.42],
    [0.56, 0.17, 0.20],
    [0.14, 0.09, 0.10],
    [0.44, 0.61, 0.21],
    [0.79, 0.55, 0.21],
    [0.12, 0.22, 0.33],
    [0.16, 0.45, 0.18],
    [0.48, 0.08, 0.15],
    [0.67, 0.49, 0.11],
    [0.51, 0.18, 0.23],
    [0.15, 0.31, 0.24],
    [0.83, 1.00, 0.84],
    [0.60, 0.75, 0.64],
    [0.41, 0.54, 0.43],
    [0.24, 0.30, 0.29],
    [0.15, 0.24, 0.19],
    [0.11, 0.13, 0.11]
], dtype=np.float32)

img1 = cv2.resize(cv2.imread("img/reference_image1_cmyk_large.png", cv2.IMREAD_COLOR_RGB), (3,3), interpolation=cv2.INTER_NEAREST)
img2 = cv2.resize(cv2.imread("img/reference_image2_cmyk_large.png", cv2.IMREAD_COLOR_RGB), (6,4), interpolation=cv2.INTER_NEAREST)

plt.imshow(img1)
plt.show()
plt.imshow(img2)
plt.show()

# 正解データ
Y = np.concatenate([img1.reshape([-1, 3])/255, img2.reshape([-1, 3])/255], axis=0).astype(np.float32)

X_tensor = torch.tensor(X, dtype=torch.float32)
Y_tensor = torch.tensor(Y, dtype=torch.float32)

# モデル定義
class ColorNet(nn.Module):
    def __init__(self):
        super(ColorNet, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(3, 100),
            nn.ReLU(),
            nn.Linear(100, 100),
            nn.ReLU(),
            nn.Linear(100, 3),
        )

    def forward(self, x):
        return self.model(x)

model = ColorNet()
X_tensor.shape
Y_tensor.shape

# 損失関数（MSE）
criterion = nn.MSELoss()

# 最適化手法
optimizer = optim.Adam(model.parameters(), lr=0.01)

# L1正則化の係数
lambda_l1 = 1e-6

# 学習ループ
epochs = 50000
for epoch in range(epochs):
    optimizer.zero_grad()

    outputs = model(X_tensor)
    mse = criterion(outputs, Y_tensor)

    # --- L1 正則化-----------------------------
    l1 = torch.tensor(0.0, requires_grad=False)
    for name, p in model.named_parameters():
        if 'weight' in name:
            l1 = l1 + p.abs().sum()
    loss = mse + lambda_l1 * l1
    # -----------------------------------------

    loss.backward()
    optimizer.step()

    if epoch % 500 == 0:
        print(f'Epoch [{epoch}/{epochs}]  MSE: {mse.item():.6f}  L1: {l1.item():.2f}  Loss: {loss.item():.6f}')

with torch.no_grad():
    predictions = model(X_tensor)
    print("\n予測結果：")
    print(predictions.numpy())

def convert_to_cpp_array(tensor: torch.Tensor, name: str, dtype: str = "float"):
    flat = tensor.detach().numpy().flatten()
    array_str = f"{dtype} {name}[] = {{"
    array_str += ", ".join(map(str, flat))
    array_str += "};"
    return array_str

cpp_code = ""

layer_idx = 1
for layer in model.model:
    if isinstance(layer, torch.nn.Linear):
        cpp_code += convert_to_cpp_array(layer.weight, f"weight_{layer_idx}") + "\n"
        cpp_code += convert_to_cpp_array(layer.bias,   f"bias_{layer_idx}") + "\n"
        layer_idx += 1

with open("model_parameters.h", "w") as f:
    f.write(cpp_code)

print("\nmodel_parameters.hを出力")

print("X:", X.shape)
print("Y:", Y.shape)
print("X_tensor:", X_tensor.shape)
print("Y_tensor:", Y_tensor.shape)

from pathlib import Path
import re
import numpy as np

header_source = Path("model_parameters.h")
zero_rates = [0.20, 0.40, 0.60, 0.80]
output_dir = Path("csr+rgb_impact_h")

parameters = {
    name: np.fromstring(values, sep=",", dtype=np.float32)
    for name, values in re.findall(
        r"float\s+(\w+)\s*\[\s*\]\s*=\s*\{([^}]*)\}",
        header_source.read_text()
    )
}
hidden_size = len(parameters["bias_1"])
if not 1 <= hidden_size <= 256:
    raise ValueError("列番号がuint8_tの範囲外")
expected_sizes = {
    "weight_1": hidden_size * 3,
    "bias_1": hidden_size,
    "weight_2": hidden_size * hidden_size,
    "bias_2": hidden_size,
    "weight_3": 3 * hidden_size,
    "bias_3": 3,
}
for name, size in expected_sizes.items():
    if name not in parameters or parameters[name].size != size:
        raise ValueError(f"{name}の要素数がモデル構成と不一致")
    if not np.isfinite(parameters[name]).all():
        raise ValueError(f"{name}に非有限値")
if not all(0 <= rate < 1 for rate in zero_rates):
    raise ValueError("zero_ratesは0以上1未満")
inputs = np.asarray(X, dtype=np.float32)
targets = np.asarray(Y, dtype=np.float32)
if inputs.shape != targets.shape or inputs.ndim != 2 or inputs.shape[1] != 3 or not len(inputs):
    raise ValueError("XとYは同じ行数のRGB配列")
if not np.isfinite(inputs).all() or not np.isfinite(targets).all():
    raise ValueError("XまたはYに非有限値")

weight_2 = parameters["weight_2"].reshape(hidden_size, hidden_size)
layer1 = np.maximum(
    inputs @ parameters["weight_1"].reshape(hidden_size, 3).T + parameters["bias_1"],
    0,
)

def predict_with_weight(weight):
    layer2 = np.maximum(layer1 @ weight.T + parameters["bias_2"], 0)
    return layer2 @ parameters["weight_3"].reshape(3, hidden_size).T + parameters["bias_3"]

baseline = predict_with_weight(weight_2)
baseline_mse = np.mean((baseline - targets) ** 2)
importance = np.empty(weight_2.size, dtype=np.float64)
temporary_weight = weight_2.copy()
for index in range(weight_2.size):
    original = temporary_weight.flat[index]
    temporary_weight.flat[index] = 0
    importance[index] = np.mean((predict_with_weight(temporary_weight) - targets) ** 2) - baseline_mse
    temporary_weight.flat[index] = original

order = np.argsort(importance, kind="stable")

def cpp_array(values, name, dtype="float"):
    return f"{dtype} {name}[] = {{" + ", ".join(map(str, np.asarray(values).ravel())) + "};\n"

print(f"非圧縮: 学習MSE（RGB 0〜1）={baseline_mse:.8f}")
for rate in zero_rates:
    pruned = weight_2.copy()
    pruned.ravel()[order[:int(rate * weight_2.size)]] = 0
    rows, columns = np.nonzero(pruned)
    values = pruned[rows, columns]
    if not len(values) or len(values) > np.iinfo(np.uint16).max:
        raise ValueError("非ゼロ数がCSRヘッダの範囲外")
    row_ptr = np.r_[0, np.cumsum(np.bincount(rows, minlength=hidden_size))]
    restored = np.zeros_like(pruned)
    for row in range(hidden_size):
        start, end = row_ptr[row:row + 2]
        restored[row, columns[start:end]] = values[start:end]
    np.testing.assert_array_equal(restored, pruned)

    layer2 = np.empty_like(layer1)
    for row in range(hidden_size):
        total = np.full(len(inputs), parameters["bias_2"][row], dtype=np.float32)
        for index in range(row_ptr[row], row_ptr[row + 1]):
            total += values[index] * layer1[:, columns[index]]
        layer2[:, row] = np.maximum(total, 0)
    predictions = layer2 @ parameters["weight_3"].reshape(3, hidden_size).T + parameters["bias_3"]
    np.testing.assert_allclose(predictions, predict_with_weight(pruned), rtol=2e-5, atol=2e-6)
    mse = np.mean((predictions - targets) ** 2)
    rgb = np.floor(np.clip(predictions, 0, 1) * 255)
    ppm_mse = np.mean((rgb - targets * 255) ** 2)

    cpp_code = "".join([
        cpp_array(parameters["weight_1"], "weight_1"),
        cpp_array(parameters["bias_1"], "bias_1"),
        cpp_array(values, "values"),
        cpp_array(columns, "col_idx", "uint8_t"),
        cpp_array(row_ptr, "row_ptr", "uint16_t"),
        cpp_array(parameters["bias_2"], "bias_2"),
        cpp_array(parameters["weight_3"], "weight_3"),
        cpp_array(parameters["bias_3"], "bias_3"),
    ])
    case_dir = output_dir / f"D_zero_{rate * 100:g}"
    case_dir.mkdir(parents=True, exist_ok=True)
    header_path = case_dir / f"model_parameters_{hidden_size}.h"
    header_path.write_text(cpp_code)
    print(
        f"{header_path}: ゼロ率={1 - len(values) / weight_2.size:.2%}, "
        f"NNZ={len(values)}, 学習MSE（RGB 0〜1）={mse:.8f}, "
        f"整数化後MSE（RGB 0〜255）={ppm_mse:.2f}"
    )
