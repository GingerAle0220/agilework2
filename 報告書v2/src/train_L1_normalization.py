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
            nn.Linear(3, 80),
            nn.ReLU(),
            nn.Linear(80, 80),
            nn.ReLU(),
            nn.Linear(80, 3),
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
