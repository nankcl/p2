"""
ByteTrack 多目标跟踪器封装模块
使用 supervision 库的 ByteTrack 实现。
仅对 truck（car_number）检测进行跟踪。
"""
import logging
import numpy as np
import supervision as sv

import config
from utils import bbox_center

logger = logging.getLogger(__name__)


class TruckTracker:
    """ByteTrack 跟踪器封装"""

    def __init__(self, fps=25):
        """
        初始化 ByteTrack 跟踪器。
        
        参数:
            fps: 视频帧率，用于 ByteTrack 内部缓冲计算
        """
        self.byte_track = sv.ByteTrack(
            track_activation_threshold=config.TRACK_THRESH,
            lost_track_buffer=config.TRACK_BUFFER,
            minimum_matching_threshold=config.MATCH_THRESH,
            frame_rate=fps,
        )
        logger.info(
            f"ByteTrack 初始化: thresh={config.TRACK_THRESH}, "
            f"buffer={config.TRACK_BUFFER}, match={config.MATCH_THRESH}, fps={fps}"
        )

    def update(self, truck_detections):
        """
        用当前帧的 truck 检测更新跟踪器。
        
        参数:
            truck_detections: 检测列表 [{bbox, confidence, class_id, ...}]
        返回:
            跟踪结果列表，每个元素为 dict:
            {
                "track_id": int,
                "bbox": (x1, y1, x2, y2),
                "confidence": float,
                "center": (cx, cy)
            }
        """
        if not truck_detections:
            # 无检测时也要更新跟踪器（维护内部状态）
            empty_det = sv.Detections.empty()
            self.byte_track.update_with_detections(empty_det)
            return []

        # 构建 supervision Detections 对象
        n = len(truck_detections)
        xyxy = np.array([d["bbox"] for d in truck_detections], dtype=np.float32)
        confidence = np.array([d["confidence"] for d in truck_detections], dtype=np.float32)
        class_id = np.array([d["class_id"] for d in truck_detections], dtype=int)

        sv_detections = sv.Detections(
            xyxy=xyxy,
            confidence=confidence,
            class_id=class_id,
        )

        # ByteTrack 更新
        tracked = self.byte_track.update_with_detections(sv_detections)

        # 提取结果
        results = []
        if tracked.tracker_id is not None and len(tracked.tracker_id) > 0:
            for i in range(len(tracked.tracker_id)):
                bbox = tuple(int(v) for v in tracked.xyxy[i])
                results.append({
                    "track_id": int(tracked.tracker_id[i]),
                    "bbox": bbox,
                    "confidence": float(tracked.confidence[i]) if tracked.confidence is not None else 0.0,
                    "center": bbox_center(bbox),
                })

        return results
