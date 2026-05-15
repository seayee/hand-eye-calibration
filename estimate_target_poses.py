#!/usr/bin/env python3
import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np

'''
    读取上一阶段采集到的棋盘格图片，
    利用相机内参和 OpenCV 的 solvePnP 算法，计算出每一张图片中棋盘格（标定板）相对于相机的精确位置和姿态
'''
def parse_pattern(value):
    # 解析棋盘格内角点数量
    parts = value.lower().replace("x", ",").split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("pattern must look like 7x7")
    return int(parts[0]), int(parts[1])


def rotation_matrix_to_quaternion(rotation):
    # 将旋转矩阵转换为四元数
    trace = np.trace(rotation)
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (rotation[2, 1] - rotation[1, 2]) / s
        qy = (rotation[0, 2] - rotation[2, 0]) / s
        qz = (rotation[1, 0] - rotation[0, 1]) / s
    else:
        diag = np.diag(rotation)
        idx = int(np.argmax(diag))
        if idx == 0:
            s = np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
            qw = (rotation[2, 1] - rotation[1, 2]) / s
            qx = 0.25 * s
            qy = (rotation[0, 1] + rotation[1, 0]) / s
            qz = (rotation[0, 2] + rotation[2, 0]) / s
        elif idx == 1:
            s = np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
            qw = (rotation[0, 2] - rotation[2, 0]) / s
            qx = (rotation[0, 1] + rotation[1, 0]) / s
            qy = 0.25 * s
            qz = (rotation[1, 2] + rotation[2, 1]) / s
        else:
            s = np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
            qw = (rotation[1, 0] - rotation[0, 1]) / s
            qx = (rotation[0, 2] + rotation[2, 0]) / s
            qy = (rotation[1, 2] + rotation[2, 1]) / s
            qz = 0.25 * s
    return np.array([qx, qy, qz, qw], dtype=np.float64)


def make_object_points(pattern, square_x, square_y):
    # 构造棋盘格角点的三维坐标
    cols, rows = pattern
    points = np.zeros((rows * cols, 3), np.float32)
    grid_x, grid_y = np.meshgrid(np.arange(cols), np.arange(rows))
    points[:, 0] = grid_x.reshape(-1) * square_x
    points[:, 1] = grid_y.reshape(-1) * square_y
    return points


def find_corners(gray, pattern):
    # 检测图像中的棋盘格角点
    if hasattr(cv2, "findChessboardCornersSB"):
        ok, corners = cv2.findChessboardCornersSB(
            gray,
            pattern,
            flags=cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if ok:
            return True, corners, "SB"

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if ok:
        corners = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
        )
        return True, corners, "classic"
    return False, None, "none"


def reprojection_rmse(object_points, image_points, rvec, tvec, camera_matrix, dist_coeffs):
    # 计算重投影误差
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs)
    residual = projected.reshape(-1, 2) - image_points.reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))


def load_camera_info(path):
    # 读取相机内参
    with open(path, "r", encoding="utf-8") as f:
        info = json.load(f)
    camera_matrix = np.array(info["K"], dtype=np.float64).reshape(3, 3)
    dist_coeffs = np.array(info.get("D", []), dtype=np.float64).reshape(-1, 1)
    if dist_coeffs.size == 0:
        dist_coeffs = np.zeros((5, 1), dtype=np.float64)
    return info, camera_matrix, dist_coeffs


def main():
    # 用 solvePnP 求棋盘格相对相机的位姿
    parser = argparse.ArgumentParser(description="Estimate checkerboard target poses with solvePnP.")
    parser.add_argument("--dataset", default="/home/qq/catkin_ws/calibration/result/dataset_20260511_174344")
    parser.add_argument("--pattern", type=parse_pattern, default=(7, 7), help="inner corners, e.g. 7x7")
    parser.add_argument("--board-width", type=float, default=0.27, help="checkerboard plane width in meters")
    parser.add_argument("--board-height", type=float, default=0.27, help="checkerboard texture height in meters")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    image_dir = os.path.join(args.dataset, "images")
    camera_info_path = os.path.join(args.dataset, "camera_info.json")
    output_path = args.output or os.path.join(args.dataset, "target_poses.csv")

    _, camera_matrix, dist_coeffs = load_camera_info(camera_info_path)

    # 7x7 内角点对应 8x8 方格
    square_x = args.board_width / (args.pattern[0] + 1)
    square_y = args.board_height / (args.pattern[1] + 1)
    object_points = make_object_points(args.pattern, square_x, square_y)

    images = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp"):
        images.extend(glob.glob(os.path.join(image_dir, ext)))
    images = sorted(images)
    if not images:
        print(f"No images found in {image_dir}")
        return 1

    rows = []
    for index, image_path in enumerate(images):
        # 逐张图片检测角点并求解位姿
        image = cv2.imread(image_path)
        if image is None:
            print(f"{os.path.basename(image_path)} read_failed")
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, corners, method = find_corners(gray, args.pattern)
        if not found:
            print(f"{os.path.basename(image_path)} corners_found=False")
            continue

        ok, rvec, tvec = cv2.solvePnP(
            # object_points 是三维角点，corners 是图像角点
            object_points,
            corners,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            print(f"{os.path.basename(image_path)} solvepnp=False")
            continue

        rotation, _ = cv2.Rodrigues(rvec)
        quat = rotation_matrix_to_quaternion(rotation)
        rmse = reprojection_rmse(object_points, corners, rvec, tvec, camera_matrix, dist_coeffs)

        rows.append(
            {
                "index": index,
                "image": image_path,
                "pattern_cols": args.pattern[0],
                "pattern_rows": args.pattern[1],
                "square_x_m": square_x,
                "square_y_m": square_y,
                "corner_method": method,
                "reprojection_rmse_px": rmse,
                "target_to_camera_tx": float(tvec[0]),
                "target_to_camera_ty": float(tvec[1]),
                "target_to_camera_tz": float(tvec[2]),
                "target_to_camera_qx": float(quat[0]),
                "target_to_camera_qy": float(quat[1]),
                "target_to_camera_qz": float(quat[2]),
                "target_to_camera_qw": float(quat[3]),
                "rvec_x": float(rvec[0]),
                "rvec_y": float(rvec[1]),
                "rvec_z": float(rvec[2]),
            }
        )
        print(f"{os.path.basename(image_path)} solvepnp=True rmse={rmse:.4f}px t={tvec.reshape(-1)}")

    if not rows:
        print("No valid target poses estimated")
        return 2

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        # 保存每张图片对应的棋盘格位姿
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    mean_rmse = float(np.mean([row["reprojection_rmse_px"] for row in rows]))
    print(f"done: {len(rows)}/{len(images)} target poses")
    print(f"mean reprojection rmse: {mean_rmse:.4f}px")
    print(f"output: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
