#!/usr/bin/env python3
import argparse
import glob
import os
import cv2

DEFAULT_PATTERNS = [(7, 7), (8, 7), (7, 8), (8, 5), (5, 8), (7, 6), (6, 7)]


def parse_pattern(value):
    # 解析棋盘格内角点数量
    if not value:
        return None
    parts = value.lower().replace('x', ',').split(',')
    if len(parts) != 2:
        raise argparse.ArgumentTypeError('pattern must look like 7x7')
    return (int(parts[0]), int(parts[1]))


def find_corners(gray, pattern):
    # 优先使用 SB 方法，仿真棋盘格更稳定
    if hasattr(cv2, 'findChessboardCornersSB'):
        ok, corners = cv2.findChessboardCornersSB(
            gray,
            pattern,
            flags=cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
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
    return False, corners, 'none'


def detect_one(img_path, patterns, output_dir):
    # 读取单张图片并尝试检测棋盘格角点
    img = cv2.imread(img_path)
    if img is None:
        print(f'{os.path.basename(img_path)}: cannot read')
        return False

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found = False
    used_pattern = None
    used_method = None
    corners = None

    for pattern in patterns:
        # 逐个尝试可能的棋盘格规格
        ok, pts, method = find_corners(gray, pattern)
        if ok:
            found = True
            used_pattern = pattern
            used_method = method
            corners = pts
            break

    print(f'{os.path.basename(img_path)} found={found} pattern={used_pattern} method={used_method}')

    vis = img.copy()
    if found:
        # 将检测到的角点画到结果图上
        cv2.drawChessboardCorners(vis, used_pattern, corners, found)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, 'detected_' + os.path.basename(img_path))
    cv2.imwrite(out_path, vis)
    return found


def main():
    # 批量读取图片并保存检测结果
    parser = argparse.ArgumentParser(description='Detect checkerboard corners from saved ROS camera images.')
    parser.add_argument('--image-dir', default='/home/qq/catkin_ws/calibration/result/images')
    parser.add_argument('--output-dir', default='/home/qq/catkin_ws/calibration/result/corners')
    parser.add_argument('--pattern', type=parse_pattern, default=None, help='inner corners, e.g. 7x7')
    args = parser.parse_args()

    patterns = [args.pattern] if args.pattern else DEFAULT_PATTERNS
    images = []
    for ext in ('*.png', '*.jpg', '*.jpeg', '*.bmp'):
        images.extend(glob.glob(os.path.join(args.image_dir, ext)))
    images = sorted(images)

    if not images:
        print(f'No images found in {args.image_dir}')
        print('Save one first, for example:')
        print('rosrun image_view image_saver image:=/camera/rgb/image_raw _filename_format:=/home/qq/catkin_ws/calibration/result/images/frame%04d.png')
        return 1

    ok_count = sum(detect_one(p, patterns, args.output_dir) for p in images)
    print(f'done: {ok_count}/{len(images)} images detected')
    print(f'output: {args.output_dir}')
    return 0 if ok_count else 2


if __name__ == '__main__':
    raise SystemExit(main())
