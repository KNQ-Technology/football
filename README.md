# PnLCalib Football Calibration

本项目提供了基于 PnLCalib 的足球场图像和视频的标定（相机参数估计）使用教程。通过该项目代码，您可以实现对包含标注线和关键点的足球场图像及视频进行分析及标定，并获取其相机参数（包括内参和外参）信息。

项目根目录提供了 **`calibrate.py`** 一体化脚本，支持图片、视频、视频抽帧三种模式，并自动将推理结果保存为 JSON 文件。

---

## 环境准备

```bash
conda create -n pnl-calib python=3.10 -y
conda activate pnl-calib
cd ~/football/PnLCalib
pip install -r requirements.txt
```

确保项目（`PnLCalib/` 目录下）中已经下载了对应的预训练权重文件。如果没有，可以通过以下命令下载：
```bash
cd PnLCalib
wget https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp
wget https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines
```

---

## 一体化标定脚本 calibrate.py

`calibrate.py` 位于项目根目录，**无需切换到 `PnLCalib/` 子目录**，即可直接完成：

- 场地标定（图片 / 视频 / 视频抽帧）
- 将标定后的可视化结果保存到指定路径
- 将每帧推理结果（相机内外参等）保存为 JSON 文件

### 参数说明

| 参数 | 必填 | 说明 |
|------|------|------|
| `--input_path` | ✅ | 输入文件路径（图片或视频） |
| `--input_type` | ✅ | 输入类型：`image` / `video` / `video_frames` |
| `--output_dir` | ✅ | 输出目录，所有结果均保存于此 |
| `--weights_kp` | ✅ | 关键点模型权重路径（`SV_kp`） |
| `--weights_line` | ✅ | 线段模型权重路径（`SV_lines`） |
| `--kp_threshold` | — | 关键点置信度阈值（默认 `0.3434`） |
| `--line_threshold` | — | 线段置信度阈值（默认 `0.7867`） |
| `--pnl_refine` | — | 启用 PnL 非线性优化精修（提高精度，略慢） |
| `--frame_step` | — | 视频模式：每隔 N 帧处理一次（默认 `1`） |
| `--device` | — | 推理设备，如 `cuda:0` 或 `cpu`（默认 `cuda:0`） |

### 模式一：图片标定

```bash
python calibrate.py \
    --input_path images/image0.png \
    --input_type image \
    --output_dir results \
    --weights_kp PnLCalib/SV_kp \
    --weights_line PnLCalib/SV_lines \
    --pnl_refine
```

**输出：**
```
results/
├── image0_calibrated.jpg   # 叠加了场地线段投影的标定结果图
└── image0_result.json      # 完整的相机参数（内参 + 外参）
```

### 模式二：视频标定

对视频**每帧**标定，输出标定后视频及所有帧的汇总 JSON。

```bash
python calibrate.py \
    --input_path videos/final.mp4 \
    --input_type video \
    --output_dir results \
    --weights_kp PnLCalib/SV_kp \
    --weights_line PnLCalib/SV_lines \
    --pnl_refine
```

**输出：**
```
results/
├── final_calibrated.mp4   # 叠加场地线段投影的标定视频
└── final_results.json     # 逐帧相机参数列表
```

### 模式三：视频抽帧标定

每隔 `frame_step` 帧推理一次（中间帧沿用上一次标定结果），输出标定后视频及抽帧结果 JSON。

```bash
python calibrate.py \
    --input_path videos/final.mp4 \
    --input_type video_frames \
    --output_dir results \
    --weights_kp PnLCalib/SV_kp \
    --weights_line PnLCalib/SV_lines \
    --pnl_refine \
    --frame_step 10
```

**输出：**
```
results/
├── final_10_calibrated.mp4   # 完整视频，每 10 帧刷新一次标定叠加结果
└── final_10_results.json     # 仅含被抽到的帧，列表形式
```

### JSON 结果格式

**图片模式**输出单个对象：

```json
{
    "mode": "ground_plane",
    "rep_err": 1.596,
    "cam_params": {
        "pan_degrees": 30.9,
        "tilt_degrees": 81.7,
        "roll_degrees": -0.55,
        "x_focal_length": 3814.3,
        "y_focal_length": 3814.3,
        "principal_point": [617.0, 347.0],
        "position_meters": [-0.68, 72.97, -15.07],
        "rotation_matrix": [[...], [...], [...]]
    }
}
```

**视频 / 视频抽帧模式**输出列表，每个元素含 `frame_idx` 字段标明原视频帧号：

```json
[
    {"frame_idx": 0,  "mode": "full", "rep_err": 2.3, "cam_params": {...}},
    {"frame_idx": 10, "mode": "full", "rep_err": 1.8, "cam_params": {...}},
    {"frame_idx": 20, "result": null},
    ...
]
```

> `"result": null` 表示该帧标定失败（特征点不足等原因）。