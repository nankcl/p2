"""
宸ュ叿鍑芥暟妯″潡
鍖呭惈鍑犱綍璁＄畻銆丷OI澶勭悊銆佸彲瑙嗗寲缁樺埗銆佹椂闂存牸寮忓寲绛夈€?
"""
import json
import math
import logging
import numpy as np
import cv2

logger = logging.getLogger(__name__)


# ============================================================
# 鍑犱綍璁＄畻
# ============================================================

def compute_iou(bbox_a, bbox_b):
    """
    璁＄畻涓や釜杈规鐨勬爣鍑?IoU = intersection / union
    bbox 鏍煎紡: (x1, y1, x2, y2)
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
    璁＄畻 IoMin = intersection / min(area_a, area_b)
    鐢ㄤ簬澶勭悊澶у皬妗嗘偓娈婄殑鍖归厤鍦烘櫙銆?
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
    """杩斿洖杈规涓績鐐?(cx, cy)銆俠box 鏍煎紡: (x1, y1, x2, y2)"""
    return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)


def bbox_area(bbox):
    """杩斿洖杈规闈㈢Н銆俠box 鏍煎紡: (x1, y1, x2, y2)"""
    return max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])


def euclidean_distance(p1, p2):
    """璁＄畻涓ょ偣涔嬮棿鐨勬姘忚窛绂?"""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


# ============================================================
# ROI 澶勭悊
# ============================================================

def load_roi(json_path):
    """
    浠?JSON 鏂囦欢鍔犺浇 ROI 澶氳竟褰㈠潗鏍囥€?
    杩斿洖: numpy array of shape (N, 2) 鎴?None锛堝鏋滄枃浠朵笉瀛樺湪鎴朢OI涓虹┖锛?
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        points = data.get("roi_points", [])
        if len(points) < 3:
            logger.warning("ROI 鐐规暟涓嶈冻 3 涓紝灏嗕娇鐢ㄥ叏鐢婚潰")
            return None
        return np.array(points, dtype=np.int32)
    except FileNotFoundError:
        logger.warning(f"ROI 鏂囦欢涓嶅瓨鍦? {json_path}")
        return None
    except (json.JSONDecodeError, KeyError) as e:
        logger.error(f"ROI 鏂囦欢瑙ｆ瀽閿欒: {e}")
        return None


def point_in_roi(point, roi_polygon):
    """
    鍒ゆ柇鐐规槸鍚﹀湪 ROI 澶氳竟褰㈠唴銆?
    point: (x, y)
    roi_polygon: numpy array of shape (N, 2) 鎴?None
    濡傛灉 roi_polygon 涓?None锛岃繑鍥?True锛堜笉闄愬埗 ROI锛夈€?
    """
    if roi_polygon is None:
        return True
    result = cv2.pointPolygonTest(roi_polygon.reshape(-1, 1, 2).astype(np.float32),
                                  (float(point[0]), float(point[1])), False)
    return result >= 0


# ============================================================
# 鏃堕棿宸ュ叿
# ============================================================

def frame_to_time(frame_idx, fps):
    """甯у彿杞棰戞椂闂达紙绉掞級"""
    if fps <= 0:
        return 0.0
    return frame_idx / fps


def format_timestamp(seconds):
    """绉掓暟杞?HH:MM:SS 鏍煎紡"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# ============================================================
# 鍙鍖?
# ============================================================

def draw_debug_frame(frame, active_trucks, roi_polygon, bucket_detections,
                     bucket_matches, frame_idx, fps):
    """
    鍦ㄥ抚涓婄粯鍒惰皟璇曚俊鎭€?

    鍙傛暟:
        frame: BGR 鍘熷甯?
        active_trucks: dict {track_id: Truck}
        roi_polygon: ROI 澶氳竟褰?numpy array 鎴?None
        bucket_detections: 褰撳墠甯х殑 bucket 妫€娴嬪垪琛?
        bucket_matches: dict {bucket_idx: track_id} 鍖归厤缁撴灉
        frame_idx: 褰撳墠甯у彿
        fps: 瑙嗛甯х巼
    杩斿洖:
        鏍囨敞鍚庣殑甯?
    """
    vis = frame.copy()
    current_time = frame_to_time(frame_idx, fps)

    # 1. 缁樺埗 ROI 鍖哄煙
    if roi_polygon is not None:
        overlay = vis.copy()
        cv2.fillPoly(overlay, [roi_polygon], (0, 180, 0, 80))
        cv2.addWeighted(overlay, 0.2, vis, 0.8, 0, vis)
        cv2.polylines(vis, [roi_polygon], isClosed=True, color=(0, 255, 0), thickness=2)

    # 2. 缁樺埗姣忚締娲昏穬鍗¤溅
    for track_id, truck in active_trucks.items():
        x1, y1, x2, y2 = truck.bbox
        color = (0, 0, 255) if truck.is_dumping else (255, 200, 0)

        # 鍗¤溅杈规
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        # 鐘舵€佹爣绛?
        state_text = "DUMPING" if truck.is_dumping else "WAITING"
        label = f"ID:{track_id} | {state_text}"
        if truck.is_dumping:
            elapsed = current_time - truck.dump_start_time
            label += f" | {elapsed:.1f}s"
            # 鍗歌揣杞
            round_num = len(truck.dump_records) + 1
            label += f" | R{round_num}"

        # 缁樺埗鏍囩鑳屾櫙
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(vis, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
        cv2.putText(vis, label, (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # 3. 缁樺埗 bucket 妫€娴嬫
    for i, det in enumerate(bucket_detections):
        bx1, by1, bx2, by2 = det["bbox"]
        matched_tid = bucket_matches.get(i)
        if det["class_id"] == 1:  # bucket_tilted
            bcolor = (0, 0, 200)
        else:  # bucket_horizontal
            bcolor = (0, 200, 0)

        # 铏氱嚎鏁堟灉锛氱敤鐭嚎娈电粯鍒?
        _draw_dashed_rect(vis, (bx1, by1), (bx2, by2), bcolor, 2)
        if matched_tid is not None:
            cv2.putText(vis, f"->ID:{matched_tid}", (bx1, by1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, bcolor, 1)

    # 4. 甯т俊鎭爮
    info_text = (f"Frame: {frame_idx} | Time: {format_timestamp(current_time)} | "
                 f"Active: {len(active_trucks)}")
    cv2.rectangle(vis, (0, 0), (600, 35), (0, 0, 0), -1)
    cv2.putText(vis, info_text, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return vis


def _draw_dashed_rect(img, pt1, pt2, color, thickness, dash_length=10):
    """缁樺埗铏氱嚎鐭╁舰"""
    x1, y1 = pt1
    x2, y2 = pt2
    # 鍥涙潯杈?
    _draw_dashed_line(img, (x1, y1), (x2, y1), color, thickness, dash_length)
    _draw_dashed_line(img, (x2, y1), (x2, y2), color, thickness, dash_length)
    _draw_dashed_line(img, (x2, y2), (x1, y2), color, thickness, dash_length)
    _draw_dashed_line(img, (x1, y2), (x1, y1), color, thickness, dash_length)


def _draw_dashed_line(img, pt1, pt2, color, thickness, dash_length):
    """缁樺埗铏氱嚎"""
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
    """閰嶇疆鏃ュ織绯荤粺锛氭枃浠?+ 鎺у埗鍙板弻杈撳嚭"""
    import os
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    # 娓呴櫎宸叉湁 handlers锛岄伩鍏嶉噸澶?
    root_logger.handlers.clear()

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # 鏂囦欢 handler
    fh = logging.FileHandler(log_file, encoding="utf-8", mode="w")
    fh.setFormatter(formatter)
    root_logger.addHandler(fh)

    # 鎺у埗鍙?handler
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    root_logger.addHandler(ch)
