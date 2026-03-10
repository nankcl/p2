"""
工具函数模块
包含几何计算、ROI处理、可视化绘制、时间格式化等。
"""
import json
import math
import logging
import numpy as np
import cv2

logger = logging.getLogger(__name__)


# ============================================================
# 几何计算
# ============================================================

def compute_iou(bbox_a, bbox_b):
    """
    计算两个边框的标准 IoU = intersection / union
    bbox 格式: (x1, y1, x2, y2)
    """
    x1 = max(bbox_a[0], bbox_b[0])
    y1 = max(bbox_a[1], bbox_b[1])
    x2 = min(bbox_a[2], bbox_b[2])
    y2 = min(bbox_a[3], bbox_b[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    intersection = inter_w * inter_h

    area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
    area_b = (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])
    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0
    return intersection / union


def compute_iomin(bbox_a, bbox_b):
    """
    计算 IoMin = intersection / min(area_a, area_b)
    用于处理大小框悬殊的匹配场景。
    """
    x1 = max(bbox_a[0], bbox_b[0])
    y1 = max(bbox_a[1], bbox_b[1])
    x2 = min(bbox_a[2], bbox_b[2])
    y2 = min(bbox_a[3], bbox_b[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    intersection = inter_w * inter_h

    area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
    area_b = (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])
    min_area = min(area_a, area_b)

    if min_area <= 0:
        return 0.0
    return intersection / min_area


def bbox_center(bbox):
    """返回边框中心点 (cx, cy)。bbox 格式: (x1, y1, x2, y2)"""
    return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)


def bbox_area(bbox):
    """返回边框面积。bbox 格式: (x1, y1, x2, y2)"""
    return max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])


def euclidean_distance(p1, p2):
    """计算两点之间的欧氏距离"""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


# ============================================================
# ROI 处理
# ============================================================

def load_roi(json_path):
    """
    从 JSON 文件加载 ROI 多边形坐标。
    返回: numpy array of shape (N, 2) 或 None（如果文件不存在或ROI为空）
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        points = data.get("roi_points", [])
        if len(points) < 3:
            logger.warning("ROI 点数不足 3 个，将使用全画面")
            return None
        return np.array(points, dtype=np.int32)
    except FileNotFoundError:
        return None
    except (json.JSONDecodeError, KeyError) as e:
        logger.error(f"ROI 文件解析错误: {e}")
        return None


def point_in_roi(point, roi_polygon):
    """
    判断点是否在 ROI 多边形内。
    point: (x, y)
    roi_polygon: numpy array of shape (N, 2) 或 None
    如果 roi_polygon 为 None，返回 True（不限制 ROI）。
    """
    if roi_polygon is None:
        return True
    result = cv2.pointPolygonTest(roi_polygon.reshape(-1, 1, 2).astype(np.float32),
                                  (float(point[0]), float(point[1])), False)
    return result >= 0


# ============================================================
# 时间工具
# ============================================================

def frame_to_time(frame_idx, fps):
    """帧号转视频时间（秒）"""
    if fps <= 0:
        return 0.0
    return frame_idx / fps


def format_timestamp(seconds):
    """秒数转 HH:MM:SS 格式"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# ============================================================
# 可视化
# ============================================================

def draw_debug_frame(frame, active_trucks, roi_polygon, bucket_detections,
                     bucket_matches, frame_idx, fps):
    """
    在帧上绘制调试信息。

    参数:
        frame: BGR 原始帧
        active_trucks: dict {track_id: Truck}
        roi_polygon: ROI 多边形 numpy array 或 None
        bucket_detections: 当前帧的 bucket 检测列表
        bucket_matches: dict {bucket_idx: track_id} 匹配结果
        frame_idx: 当前帧号
        fps: 视频帧率
    返回:
        标注后的帧
    """
    vis = frame.copy()
    current_time = frame_to_time(frame_idx, fps)

    # 1. 绘制 ROI 区域
    if roi_polygon is not None:
        overlay = vis.copy()
        cv2.fillPoly(overlay, [roi_polygon], (0, 180, 0, 80))
        cv2.addWeighted(overlay, 0.2, vis, 0.8, 0, vis)
        cv2.polylines(vis, [roi_polygon], isClosed=True, color=(0, 255, 0), thickness=2)

    # 2. 绘制每辆活跃卡车
    for track_id, truck in active_trucks.items():
        x1, y1, x2, y2 = truck.bbox
        color = (0, 0, 255) if truck.is_dumping else (255, 200, 0)

        # 卡车边框
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        # 状态标签
        state_text = "DUMPING" if truck.is_dumping else "WAITING"
        label = f"ID:{track_id} | {state_text}"
        if truck.is_dumping:
            elapsed = current_time - truck.dump_start_time
            label += f" | {elapsed:.1f}s"
            # 卸货轮次
            round_num = len(truck.dump_records) + 1
            label += f" | R{round_num}"

        # 绘制标签背景
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(vis, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
        cv2.putText(vis, label, (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # 3. 绘制 bucket 检测框
    for i, det in enumerate(bucket_detections):
        bx1, by1, bx2, by2 = det["bbox"]
        matched_tid = bucket_matches.get(i)
        if det["class_id"] == 1:  # bucket_tilted
            bcolor = (0, 0, 200)
        else:  # bucket_horizontal
            bcolor = (0, 200, 0)

        # 虚线效果：用短线段绘制
        _draw_dashed_rect(vis, (bx1, by1), (bx2, by2), bcolor, 2)
        if matched_tid is not None:
            cv2.putText(vis, f"->ID:{matched_tid}", (bx1, by1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, bcolor, 1)

    # 4. 帧信息栏
    info_text = (f"Frame: {frame_idx} | Time: {format_timestamp(current_time)} | "
                 f"Active: {len(active_trucks)}")
    cv2.rectangle(vis, (0, 0), (600, 35), (0, 0, 0), -1)
    cv2.putText(vis, info_text, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return vis


def _draw_dashed_rect(img, pt1, pt2, color, thickness, dash_length=10):
    """绘制虚线矩形"""
    x1, y1 = pt1
    x2, y2 = pt2
    # 四条边
    _draw_dashed_line(img, (x1, y1), (x2, y1), color, thickness, dash_length)
    _draw_dashed_line(img, (x2, y1), (x2, y2), color, thickness, dash_length)
    _draw_dashed_line(img, (x2, y2), (x1, y2), color, thickness, dash_length)
    _draw_dashed_line(img, (x1, y2), (x1, y1), color, thickness, dash_length)


def _draw_dashed_line(img, pt1, pt2, color, thickness, dash_length):
    """绘制虚线"""
    dist = euclidean_distance(pt1, pt2)
    if dist == 0:
        return
    dx = (pt2[0] - pt1[0]) / dist
    dy = (pt2[1] - pt1[1]) / dist
    num_dashes = int(dist / (dash_length * 2))
    for i in range(num_dashes + 1):
        start_d = i * dash_length * 2
        end_d = min(start_d + dash_length, dist)
        sx = int(pt1[0] + dx * start_d)
        sy = int(pt1[1] + dy * start_d)
        ex = int(pt1[0] + dx * end_d)
        ey = int(pt1[1] + dy * end_d)
        cv2.line(img, (sx, sy), (ex, ey), color, thickness)


def setup_logging(log_file, log_level="INFO"):
    """配置日志系统：文件 + 控制台双输出"""
    import os
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    # 清除已有 handlers，避免重复
    root_logger.handlers.clear()

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # 文件 handler
    fh = logging.FileHandler(log_file, encoding="utf-8", mode="w")
    fh.setFormatter(formatter)
    root_logger.addHandler(fh)

    # 控制台 handler
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    root_logger.addHandler(ch)
