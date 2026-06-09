#!/usr/bin/env python3
"""
calibrate.py — 足球场地标定一体化脚本

支持三种输入模式：
  image        — 单张图片标定（输出标定后图片 + JSON）
  video        — 视频全帧标定（输出标定后视频 + JSON，含每帧结果）
  video_frames — 视频抽帧标定（输出每帧图片 + 每帧 JSON + 汇总 JSON）

运行示例（从项目根目录执行）：
  # 图片
  python calibrate.py \
    --input_path PnLCalib/examples/sample.jpg \
    --input_type image \
    --output_dir results/sample \
    --weights_kp PnLCalib/SV_kp \
    --weights_line PnLCalib/SV_lines

  # 视频（保存标定后视频 + 汇总 JSON）
  python calibrate.py \
    --input_path PnLCalib/examples/iniesta_sample.mp4 \
    --input_type video \
    --output_dir results/iniesta \
    --weights_kp PnLCalib/SV_kp \
    --weights_line PnLCalib/SV_lines \
    --frame_step 1

  # 视频抽帧（每 N 帧抽一张，保存图片 + 逐帧 JSON + 汇总 JSON）
  python calibrate.py \
    --input_path PnLCalib/examples/iniesta_sample.mp4 \
    --input_type video_frames \
    --output_dir results/iniesta_frames \
    --weights_kp PnLCalib/SV_kp \
    --weights_line PnLCalib/SV_lines \
    --frame_step 10
"""

import sys
import os

# 将 PnLCalib/ 加入路径，使 inference.py 及其依赖模块均可直接 import
PNLCALIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PnLCalib")
if PNLCALIB_DIR not in sys.path:
    sys.path.insert(0, PNLCALIB_DIR)

import cv2
import yaml
import torch
import json
import argparse
import numpy as np
import torchvision.transforms as T
from tqdm import tqdm

# ---------------------------------------------------------------------------
# 直接复用 inference.py 中已有的函数和常量
# ---------------------------------------------------------------------------
import inference as infer_module
from inference import (
    dict_to_serializable,       # numpy → JSON 序列化
    projection_from_cam_params, # 构建投影矩阵
    project,                    # 将场地线段叠加到图像
)

from model.cls_hrnet import get_cls_net
from model.cls_hrnet_l import get_cls_net as get_cls_net_l
from utils.utils_calib import FramebyFrameCalib


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def load_models(weights_kp: str, weights_line: str, device: str):
    """加载关键点模型和线段模型，并设置 inference 模块所需的全局变量。"""
    cfg_dir = os.path.join(PNLCALIB_DIR, "config")
    cfg   = yaml.safe_load(open(os.path.join(cfg_dir, "hrnetv2_w48.yaml"),   "r"))
    cfg_l = yaml.safe_load(open(os.path.join(cfg_dir, "hrnetv2_w48_l.yaml"), "r"))

    model = get_cls_net(cfg)
    model.load_state_dict(torch.load(weights_kp, map_location=device))
    model.to(device).eval()

    model_l = get_cls_net_l(cfg_l)
    model_l.load_state_dict(torch.load(weights_line, map_location=device))
    model_l.to(device).eval()

    # inference.py 的 inference() 函数读取模块级全局变量 device / transform2
    infer_module.device     = device
    infer_module.transform2 = T.Resize((540, 960))

    return model, model_l


def run_inference(cam, frame_bgr, model, model_l,
                  kp_threshold: float, line_threshold: float, pnl_refine: bool):
    """调用 inference.py 中的 inference() 对单帧执行标定，返回 final_params_dict。"""
    return infer_module.inference(
        cam, frame_bgr, model, model_l, kp_threshold, line_threshold, pnl_refine
    )


def save_json(data, path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 三种处理模式
# ---------------------------------------------------------------------------

def process_image(input_path: str, output_dir: str,
                  model, model_l, kp_threshold: float, line_threshold: float,
                  pnl_refine: bool):
    """单张图片标定。"""
    frame = cv2.imread(input_path)
    if frame is None:
        raise FileNotFoundError(f"无法读取图片：{input_path}")

    h, w = frame.shape[:2]
    cam = FramebyFrameCalib(iwidth=w, iheight=h, denormalize=True)

    result = run_inference(cam, frame, model, model_l, kp_threshold, line_threshold, pnl_refine)

    stem = os.path.splitext(os.path.basename(input_path))[0]
    os.makedirs(output_dir, exist_ok=True)

    if result is not None:
        P = projection_from_cam_params(result)
        annotated = project(frame, P)
    else:
        print("[警告] 本帧标定失败，将保存原始图片。")
        annotated = frame

    img_out  = os.path.join(output_dir, f"{stem}_calibrated.jpg")
    json_out = os.path.join(output_dir, f"{stem}_result.json")

    cv2.imwrite(img_out, annotated)
    save_json(dict_to_serializable(result), json_out)

    print(f"[图片] 标定结果已保存：{img_out}")
    print(f"[JSON] 推理结果已保存：{json_out}")


def process_video(input_path: str, output_dir: str,
                  model, model_l, kp_threshold: float, line_threshold: float,
                  pnl_refine: bool, frame_step: int = 1):
    """视频全帧标定，输出标定后视频 + 包含每帧结果的汇总 JSON。"""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频：{input_path}")

    fw    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cam  = FramebyFrameCalib(iwidth=fw, iheight=fh, denormalize=True)
    stem = os.path.splitext(os.path.basename(input_path))[0]
    os.makedirs(output_dir, exist_ok=True)

    video_out = os.path.join(output_dir, f"{stem}_calibrated.mp4")
    writer    = cv2.VideoWriter(video_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (fw, fh))

    json_results = []
    last_P       = None
    frame_idx    = 0

    with tqdm(total=total, desc="处理视频帧") as pbar:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_step == 0:
                result = run_inference(cam, frame, model, model_l,
                                       kp_threshold, line_threshold, pnl_refine)
                entry = {"frame_idx": frame_idx}
                entry.update(dict_to_serializable(result) if result is not None else {"result": None})
                json_results.append(entry)
                last_P = projection_from_cam_params(result) if result is not None else None

            annotated = project(frame, last_P) if last_P is not None else frame
            writer.write(annotated)
            frame_idx += 1
            pbar.update(1)

    cap.release()
    writer.release()
    print(f"[视频] 标定结果已保存：{video_out}")

    json_out = os.path.join(output_dir, f"{stem}_results.json")
    save_json(json_results, json_out)
    print(f"[JSON] 推理结果已保存：{json_out}（共 {len(json_results)} 帧）")


def process_video_frames(input_path: str, output_dir: str,
                         model, model_l, kp_threshold: float, line_threshold: float,
                         pnl_refine: bool, frame_step: int = 1):
    """视频抽帧标定：每 frame_step 帧推理一次，输出标定后视频及汇总 JSON。

    输出文件：
      <stem>_<frame_step>_calibrated.mp4  — 叠加场地线段的视频
      <stem>_results.json                 — 仅含已抽帧的推理结果列表
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频：{input_path}")

    fw    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cam  = FramebyFrameCalib(iwidth=fw, iheight=fh, denormalize=True)
    stem = os.path.splitext(os.path.basename(input_path))[0]
    os.makedirs(output_dir, exist_ok=True)

    video_out = os.path.join(output_dir, f"{stem}_{frame_step}_calibrated.mp4")
    writer    = cv2.VideoWriter(video_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (fw, fh))

    all_results = []
    last_P      = None
    frame_idx   = 0

    with tqdm(total=total, desc="抽帧 & 标定") as pbar:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_step == 0:
                result = run_inference(cam, frame, model, model_l,
                                       kp_threshold, line_threshold, pnl_refine)
                entry = {"frame_idx": frame_idx}
                entry.update(dict_to_serializable(result) if result is not None else {"result": None})
                all_results.append(entry)
                last_P = projection_from_cam_params(result) if result is not None else None

            annotated = project(frame, last_P) if last_P is not None else frame
            writer.write(annotated)
            frame_idx += 1
            pbar.update(1)

    cap.release()
    writer.release()
    print(f"[视频] 标定结果已保存：{video_out}")

    json_out = os.path.join(output_dir, f"{stem}_{frame_step}_results.json")
    save_json(all_results, json_out)
    print(f"[JSON] 推理结果已保存：{json_out}（共 {len(all_results)} 条，抽帧间隔 {frame_step}）")


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="足球场地标定一体化脚本（图片 / 视频 / 视频抽帧）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input_path",    type=str, required=True,
                        help="输入文件路径（图片或视频）")
    parser.add_argument("--input_type",    type=str, required=True,
                        choices=["image", "video", "video_frames"],
                        help="输入类型：image / video / video_frames（抽帧）")
    parser.add_argument("--output_dir",    type=str, required=True,
                        help="输出目录，所有结果均保存于此")
    parser.add_argument("--weights_kp",   type=str, required=True,
                        help="关键点模型权重路径（SV_kp）")
    parser.add_argument("--weights_line", type=str, required=True,
                        help="线段模型权重路径（SV_lines）")
    parser.add_argument("--kp_threshold",   type=float, default=0.3434,
                        help="关键点检测置信度阈值（默认 0.3434）")
    parser.add_argument("--line_threshold", type=float, default=0.7867,
                        help="线段检测置信度阈值（默认 0.7867）")
    parser.add_argument("--pnl_refine",  action="store_true",
                        help="启用 PnL 非线性优化精修（提高精度，略慢）")
    parser.add_argument("--frame_step",  type=int, default=1,
                        help="video/video_frames 模式下每隔 N 帧处理一次（默认 1）")
    parser.add_argument("--device",      type=str, default="cuda:0",
                        help="推理设备，如 cuda:0 或 cpu（默认 cuda:0）")

    args = parser.parse_args()

    # 若 CUDA 不可用则自动回退到 CPU
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print(f"[警告] {args.device} 不可用，已自动切换至 CPU。")
        args.device = "cpu"

    print(f"[信息] 加载模型（device={args.device}）...")
    model, model_l = load_models(args.weights_kp, args.weights_line, args.device)

    kw = dict(model=model, model_l=model_l,
              kp_threshold=args.kp_threshold, line_threshold=args.line_threshold,
              pnl_refine=args.pnl_refine)

    if args.input_type == "image":
        process_image(args.input_path, args.output_dir, **kw)
    elif args.input_type == "video":
        process_video(args.input_path, args.output_dir, **kw, frame_step=args.frame_step)
    elif args.input_type == "video_frames":
        process_video_frames(args.input_path, args.output_dir, **kw, frame_step=args.frame_step)

    print("[完成] 所有任务已完成。")


if __name__ == "__main__":
    main()
