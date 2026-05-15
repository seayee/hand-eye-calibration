#!/usr/bin/env python3
import argparse
import csv
import json
import os

import cv2
import numpy as np


METHODS = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def quat_to_rotation(qx, qy, qz, qw):
    # 将四元数转换为旋转矩阵
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    q /= np.linalg.norm(q)
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotation_to_quat(rotation):
    # 将旋转矩阵转换为四元数
    trace = np.trace(rotation)
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (rotation[2, 1] - rotation[1, 2]) / s
        qy = (rotation[0, 2] - rotation[2, 0]) / s
        qz = (rotation[1, 0] - rotation[0, 1]) / s
    else:
        idx = int(np.argmax(np.diag(rotation)))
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
    quat = np.array([qx, qy, qz, qw], dtype=np.float64)
    return quat / np.linalg.norm(quat)


def make_transform(rotation, translation):
    # 生成齐次变换矩阵
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = np.array(translation, dtype=np.float64).reshape(3)
    return transform


def invert_transform(transform):
    # 求齐次变换矩阵的逆
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ transform[:3, 3]
    return inverse


def rotation_error_deg(rotation):
    # 计算旋转误差角度
    value = (np.trace(rotation) - 1.0) / 2.0
    value = np.clip(value, -1.0, 1.0)
    return float(np.degrees(np.arccos(value)))


def load_robot_poses(path):
    # 读取机器人末端位姿
    poses = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("motion_ok", "True") != "True":
                continue
            if row.get("corners_found", "True") != "True":
                continue
            idx = int(row["index"])
            rotation = quat_to_rotation(
                float(row["ee_qx"]),
                float(row["ee_qy"]),
                float(row["ee_qz"]),
                float(row["ee_qw"]),
            )
            translation = [float(row["ee_tx"]), float(row["ee_ty"]), float(row["ee_tz"])]
            poses[idx] = make_transform(rotation, translation)
    return poses


def load_target_poses(path):
    # 读取棋盘格相对相机的位姿
    poses = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx = int(row["index"])
            rotation = quat_to_rotation(
                float(row["target_to_camera_qx"]),
                float(row["target_to_camera_qy"]),
                float(row["target_to_camera_qz"]),
                float(row["target_to_camera_qw"]),
            )
            translation = [
                float(row["target_to_camera_tx"]),
                float(row["target_to_camera_ty"]),
                float(row["target_to_camera_tz"]),
            ]
            poses[idx] = make_transform(rotation, translation)
    return poses


def pair_residuals(gripper_to_base, target_to_camera, camera_to_gripper):
    # 对所有位姿对计算 AX=XB 残差
    residuals = []
    indices = list(range(len(gripper_to_base)))
    x = camera_to_gripper
    for a_pos, i in enumerate(indices):
        for j in indices[a_pos + 1 :]:
            g_i = gripper_to_base[i]
            g_j = gripper_to_base[j]
            c_i_t = target_to_camera[i]
            c_j_t = target_to_camera[j]

            a = invert_transform(g_j) @ g_i
            b = c_j_t @ invert_transform(c_i_t)
            delta = invert_transform(a @ x) @ (x @ b)
            residuals.append(
                {
                    "rotation_deg": rotation_error_deg(delta[:3, :3]),
                    "translation_m": float(np.linalg.norm(delta[:3, 3])),
                }
            )
    return residuals


def summarize(values, key):
    # 统计平均值、最大值和最小值
    data = [item[key] for item in values]
    return {
        "mean": float(np.mean(data)),
        "max": float(np.max(data)),
        "min": float(np.min(data)),
    }


def main():
    # 读取位姿数据并求解手眼标定矩阵
    parser = argparse.ArgumentParser(description="Solve eye-in-hand calibration with OpenCV calibrateHandEye.")
    parser.add_argument("--dataset", default="/home/qq/catkin_ws/calibration/result/dataset_20260511_174344")
    parser.add_argument("--method", default="PARK", choices=sorted(METHODS.keys()))
    parser.add_argument("--include-failed-motion", action="store_true")
    args = parser.parse_args()

    robot_csv = os.path.join(args.dataset, "robot_poses.csv")
    target_csv = os.path.join(args.dataset, "target_poses.csv")
    output_json = os.path.join(args.dataset, "hand_eye_result.json")

    robot_poses = load_robot_poses(robot_csv)
    target_poses = load_target_poses(target_csv)
    common = sorted(set(robot_poses.keys()) & set(target_poses.keys()))

    if len(common) < 3:
        raise RuntimeError(f"Need at least 3 paired poses, got {len(common)}")

    # 只使用机器人位姿和视觉位姿都存在的样本
    gripper_to_base = [robot_poses[i] for i in common]
    target_to_camera = [target_poses[i] for i in common]

    rotations_gripper_to_base = [pose[:3, :3] for pose in gripper_to_base]
    translations_gripper_to_base = [pose[:3, 3] for pose in gripper_to_base]
    rotations_target_to_camera = [pose[:3, :3] for pose in target_to_camera]
    translations_target_to_camera = [pose[:3, 3] for pose in target_to_camera]

    rotation_camera_to_gripper, translation_camera_to_gripper = cv2.calibrateHandEye(
        # 输入末端位姿和棋盘格位姿
        rotations_gripper_to_base,
        translations_gripper_to_base,
        rotations_target_to_camera,
        translations_target_to_camera,
        method=METHODS[args.method],
    )

    translation_camera_to_gripper = np.array(translation_camera_to_gripper, dtype=np.float64).reshape(3)
    camera_to_gripper = make_transform(rotation_camera_to_gripper, translation_camera_to_gripper)
    gripper_to_camera = invert_transform(camera_to_gripper)
    quat_camera_to_gripper = rotation_to_quat(rotation_camera_to_gripper)

    residuals = pair_residuals(gripper_to_base, target_to_camera, camera_to_gripper)

    # 保存标定结果和误差统计
    result = {
        "method": args.method,
        "pose_indices": common,
        "num_poses": len(common),
        "camera_to_gripper": {
            "translation_m": translation_camera_to_gripper.tolist(),
            "quaternion_xyzw": quat_camera_to_gripper.tolist(),
            "rotation_matrix": rotation_camera_to_gripper.tolist(),
            "transform_matrix": camera_to_gripper.tolist(),
        },
        "gripper_to_camera": {
            "translation_m": gripper_to_camera[:3, 3].tolist(),
            "quaternion_xyzw": rotation_to_quat(gripper_to_camera[:3, :3]).tolist(),
            "rotation_matrix": gripper_to_camera[:3, :3].tolist(),
            "transform_matrix": gripper_to_camera.tolist(),
        },
        "pair_residual": {
            "rotation_deg": summarize(residuals, "rotation_deg"),
            "translation_m": summarize(residuals, "translation_m"),
        },
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"method: {args.method}")
    print(f"num poses: {len(common)}")
    print("camera_to_gripper translation:", translation_camera_to_gripper)
    print("camera_to_gripper quaternion xyzw:", quat_camera_to_gripper)
    print("camera_to_gripper matrix:")
    print(camera_to_gripper)
    print("residual rotation deg:", result["pair_residual"]["rotation_deg"])
    print("residual translation m:", result["pair_residual"]["translation_m"])
    print("output:", output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
