#!/usr/bin/env python3
import argparse
import csv
import json
import os
import time
from datetime import datetime

import cv2
import moveit_commander
import rospy
import tf
from cv_bridge import CvBridge
from sensor_msgs.msg import CameraInfo, Image


DEFAULT_PATTERN = (7, 7)


class LatestImage:
    # 保存最新一帧图像和相机内参
    def __init__(self, image_topic, info_topic):
        self.bridge = CvBridge()
        self.image = None
        self.info = None
        self.image_stamp = None
        self.sub_img = rospy.Subscriber(image_topic, Image, self._image_cb, queue_size=1)
        self.sub_info = rospy.Subscriber(info_topic, CameraInfo, self._info_cb, queue_size=1)

    def _image_cb(self, msg):
        self.image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.image_stamp = msg.header.stamp.to_sec()

    def _info_cb(self, msg):
        self.info = msg

    def wait_ready(self, timeout=10.0):
        # 等待相机图像和 camera_info 都准备好
        start = time.time()
        rate = rospy.Rate(20)
        while not rospy.is_shutdown() and time.time() - start < timeout:
            if self.image is not None and self.info is not None:
                return True
            rate.sleep()
        return False


def parse_pattern(value):
    # 解析棋盘格内角点数量
    parts = value.lower().replace('x', ',').split(',')
    if len(parts) != 2:
        raise argparse.ArgumentTypeError('pattern must look like 7x7')
    return int(parts[0]), int(parts[1])


def find_checkerboard(image, pattern):
    # 检测图像中的棋盘格角点
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if hasattr(cv2, 'findChessboardCornersSB'):
        ok, corners = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            return True, corners, 'SB'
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
        return True, corners, 'classic'
    return False, None, 'none'


def lookup_pose(listener, target_frame, source_frame):
    # 从 TF 中读取坐标变换
    listener.waitForTransform(target_frame, source_frame, rospy.Time(0), rospy.Duration(3.0))
    trans, quat = listener.lookupTransform(target_frame, source_frame, rospy.Time(0))
    return trans, quat


def save_camera_info(path, msg):
    # 保存相机内参
    data = {
        'width': msg.width,
        'height': msg.height,
        'distortion_model': msg.distortion_model,
        'D': list(msg.D),
        'K': list(msg.K),
        'R': list(msg.R),
        'P': list(msg.P),
    }
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)


def build_joint_targets(current):
    # 在当前姿态附近生成小范围采样点
    offsets = [
        [0, 0, 0, 0, 0, 0],
        [0.05, 0, 0, 0, 0, 0],
        [-0.05, 0, 0, 0, 0, 0],
        [0, 0.04, 0, 0, 0, 0],
        [0, -0.04, 0, 0, 0, 0],
        [0, 0, 0.04, 0, 0, 0],
        [0, 0, -0.04, 0, 0, 0],
        [0.04, 0.03, 0, 0, 0, 0],
        [-0.04, -0.03, 0, 0, 0, 0],
    ]
    targets = []
    n = len(current) # 获取当前机械臂实际的关节数量
    for off in offsets:
        # 如果 offsets 里的模板只有6个值，但机械臂有7个关节，这里会自动补0
        padded = off[:n] + [0] * max(0, n - len(off))
        # 将机械臂当前的关节角度 (current) 与刚刚计算好的偏移量 (padded) 相加，
        # 得出 9 个新的目标关节角度列表，并返回给主程序去执行运动。
        targets.append([current[i] + padded[i] for i in range(n)])
    return targets


def main():
    # 自动移动机械臂并采集标定数据
    parser = argparse.ArgumentParser(description='Auto collect hand-eye simulation images and robot poses.')
    parser.add_argument('--output', default=None, help='dataset output directory')
    parser.add_argument('--group', default='arm')
    parser.add_argument('--image-topic', default='/camera/rgb/image_raw')
    parser.add_argument('--info-topic', default='/camera/rgb/camera_info')
    parser.add_argument('--base-frame', default='base_link')
    parser.add_argument('--ee-frame', default='Link6')
    parser.add_argument('--camera-frame', default='camera_link')
    parser.add_argument('--pattern', type=parse_pattern, default=DEFAULT_PATTERN)
    parser.add_argument('--settle', type=float, default=1.0)
    parser.add_argument('--skip-motion', action='store_true', help='capture multiple samples without moving')
    args = parser.parse_args()

    rospy.init_node('auto_collect_dataset', anonymous=True)
    moveit_commander.roscpp_initialize([])

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.output or os.path.expanduser(f'~/catkin_ws/calibration/result/dataset_{stamp}')
    image_dir = os.path.join(out_dir, 'images')
    corner_dir = os.path.join(out_dir, 'corners')
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(corner_dir, exist_ok=True)

    latest = LatestImage(args.image_topic, args.info_topic)
    if not latest.wait_ready():
        raise RuntimeError('Timed out waiting for image and camera_info topics')

    # 每个数据集只保存一份相机内参
    save_camera_info(os.path.join(out_dir, 'camera_info.json'), latest.info)

    listener = tf.TransformListener()
    rospy.sleep(1.0)

    group = moveit_commander.MoveGroupCommander(args.group)
    group.set_max_velocity_scaling_factor(0.15)
    group.set_max_acceleration_scaling_factor(0.15)
    group.set_planning_time(5.0)

    current = group.get_current_joint_values()
    targets = build_joint_targets(current)
    if args.skip_motion:
        targets = [current] * min(5, len(targets))

    csv_path = os.path.join(out_dir, 'robot_poses.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        # 记录每组样本对应的机器人和相机位姿
        writer = csv.writer(f)
        writer.writerow([
            'index', 'motion_ok', 'corners_found', 'corner_method',
            'image_path', 'corner_image_path',
            'ee_tx', 'ee_ty', 'ee_tz', 'ee_qx', 'ee_qy', 'ee_qz', 'ee_qw',
            'camera_tx', 'camera_ty', 'camera_tz', 'camera_qx', 'camera_qy', 'camera_qz', 'camera_qw',
        ])

        for idx, joints in enumerate(targets):
            rospy.loginfo('Moving to sample %d/%d', idx + 1, len(targets))
            motion_ok = True
            if not args.skip_motion:
                # 控制机械臂到目标关节角
                group.set_joint_value_target(joints)
                motion_ok = bool(group.go(wait=True))
                group.stop()
            rospy.sleep(args.settle)

            image = latest.image.copy()
            found, corners, method = find_checkerboard(image, args.pattern)

            # 保存原图和角点检测图
            image_path = os.path.join(image_dir, f'pose_{idx:03d}.png')
            corner_path = os.path.join(corner_dir, f'pose_{idx:03d}_corners.png')
            cv2.imwrite(image_path, image)

            vis = image.copy()
            if found:
                cv2.drawChessboardCorners(vis, args.pattern, corners, found)
            cv2.imwrite(corner_path, vis)

            # 保存末端和相机在基坐标系下的位姿
            ee_t, ee_q = lookup_pose(listener, args.base_frame, args.ee_frame)
            cam_t, cam_q = lookup_pose(listener, args.base_frame, args.camera_frame)

            writer.writerow([
                idx, motion_ok, found, method,
                image_path, corner_path,
                ee_t[0], ee_t[1], ee_t[2], ee_q[0], ee_q[1], ee_q[2], ee_q[3],
                cam_t[0], cam_t[1], cam_t[2], cam_q[0], cam_q[1], cam_q[2], cam_q[3],
            ])
            f.flush()
            rospy.loginfo('sample=%d motion_ok=%s corners_found=%s method=%s', idx, motion_ok, found, method)

    group.stop()
    moveit_commander.roscpp_shutdown()
    print('dataset:', out_dir)
    print('poses:', csv_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
