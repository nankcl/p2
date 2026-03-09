"""
YOLOv8 检测器封装模块
负责模型加载、推理、结果过滤和分类。
"""
import os
import logging
import numpy as np
import torch
from ultralytics import YOLO

import config

logger = logging.getLogger(__name__)


class YOLODetector:
    """YOLOv8 检测器封装"""

    def __init__(self, model_path=None, device=None):
        """
        初始化检测器。
        
        参数:
            model_path: 模型权重路径，None 则使用 config.MODEL_PATH
            device: 推理设备，None 则使用 config.DEVICE（auto 自动检测）
        """
        self.model_path = model_path or config.MODEL_PATH
        self.device = self._resolve_device(device or config.DEVICE)

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")

        logger.info(f"加载模型: {self.model_path}")
        logger.info(f"推理设备: {self.device}")

        self.model = YOLO(self.model_path)
        self.class_names = config.CLASS_NAMES

        # 预热推理
        self._warmup()

    def _resolve_device(self, device):
        """解析推理设备，auto 模式自动检测 CUDA"""
        if device == "auto":
            if torch.cuda.is_available():
                dev = "cuda:0"
                gpu_name = torch.cuda.get_device_name(0)
                logger.info(f"检测到 GPU: {gpu_name}")
                return dev
            else:
                logger.info("未检测到 GPU，使用 CPU")
                return "cpu"
        return device

    def _warmup(self):
        """用空白图像预热模型"""
        logger.info("模型预热中...")
        dummy = np.zeros((config.IMGSZ, config.IMGSZ, 3), dtype=np.uint8)
        self.model.predict(
            dummy,
            conf=config.CONF_THRESHOLD,
            iou=config.IOU_NMS_THRESHOLD,
            imgsz=config.IMGSZ,
            device=self.device,
            verbose=False
        )
        logger.info("模型预热完成")

    def detect(self, frame):
        """
        对单帧执行检测。
        
        参数:
            frame: BGR 图像 (numpy array)
        返回:
            检测结果列表，每个元素为 dict:
            {
                "bbox": (x1, y1, x2, y2),  # int 像素坐标
                "confidence": float,
                "class_id": int,
                "class_name": str
            }
        """
        results = self.model.predict(
            frame,
            conf=config.CONF_THRESHOLD,
            iou=config.IOU_NMS_THRESHOLD,
            imgsz=config.IMGSZ,
            device=self.device,
            verbose=False
        )

        detections = []
        if results and len(results) > 0:
            result = results[0]
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes
                for i in range(len(boxes)):
                    xyxy = boxes.xyxy[i].cpu().numpy()
                    conf = float(boxes.conf[i].cpu().numpy())
                    cls_id = int(boxes.cls[i].cpu().numpy())

                    detections.append({
                        "bbox": (int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])),
                        "confidence": conf,
                        "class_id": cls_id,
                        "class_name": self.class_names.get(cls_id, f"class_{cls_id}"),
                    })

        return detections

    def filter_detections(self, detections):
        """
        过滤检测结果：去掉低置信度和小面积的检测。
        """
        filtered = []
        for det in detections:
            # 置信度过滤
            if det["confidence"] < config.CONF_THRESHOLD:
                continue
            # 面积过滤
            x1, y1, x2, y2 = det["bbox"]
            area = (x2 - x1) * (y2 - y1)
            if area < config.MIN_BBOX_AREA:
                continue
            filtered.append(det)
        return filtered

    def separate_detections(self, detections):
        """
        将检测结果按类别分为两组，并对 truck 检测做去重。
        
        去重策略（两层）：
          1. bucket 分组：落在同一个 bucket bbox 内的多个 car_number 只保留最高置信度的
          2. 距离兜底：不在任何 bucket 内的 car_number 之间按距离去重
        
        返回:
            (truck_detections, bucket_detections)
            truck_detections: 去重后的 car_number 检测（每辆物理车保留一个）
            bucket_detections: bucket_tilted / bucket_horizontal 检测
        """
        raw_truck_dets = []
        bucket_dets = []
        for det in detections:
            if det["class_id"] == config.CLS_CAR_NUMBER:
                raw_truck_dets.append(det)
            elif det["class_id"] in (config.CLS_BUCKET_TILTED, config.CLS_BUCKET_HORIZONTAL):
                bucket_dets.append(det)

        truck_dets = self._deduplicate_car_numbers(raw_truck_dets, bucket_dets)
        return truck_dets, bucket_dets

    @staticmethod
    def _car_center(det):
        x1, y1, x2, y2 = det["bbox"]
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @staticmethod
    def _point_in_bbox(point, bbox):
        """判断点是否在 bbox 内"""
        return (bbox[0] <= point[0] <= bbox[2] and
                bbox[1] <= point[1] <= bbox[3])

    @staticmethod
    def _deduplicate_car_numbers(truck_dets, bucket_dets):
        """
        对 car_number 检测去重，保证每辆物理车只送一个检测给 ByteTrack。
        
        第一层：按 bucket bbox 分组
          - 对每个 bucket，找出中心落在其 bbox 内的所有 car_number
          - 每组只保留置信度最高的一个
        第二层：距离兜底
          - 未被任何 bucket 覆盖的 car_number 之间，按中心距去重
        """
        if len(truck_dets) <= 1:
            return truck_dets

        # --- 第一层：bucket 分组 ---
        claimed = set()       # 已被某个 bucket 认领的 truck_det 索引
        selected = []         # 最终保留的检测

        for b_det in bucket_dets:
            b_bbox = b_det["bbox"]
            # 找出所有中心落在此 bucket 内的 car_number
            group = []
            for i, t_det in enumerate(truck_dets):
                if i in claimed:
                    continue
                tc = YOLODetector._car_center(t_det)
                if YOLODetector._point_in_bbox(tc, b_bbox):
                    group.append(i)

            if group:
                # 只保留置信度最高的
                best_idx = max(group, key=lambda i: truck_dets[i]["confidence"])
                selected.append(truck_dets[best_idx])
                claimed.update(group)  # 整组全部标记为已处理

        # --- 第二层：距离兜底（处理不在任何 bucket 内的 car_number）---
        remaining = [truck_dets[i] for i in range(len(truck_dets)) if i not in claimed]
        if remaining:
            remaining.sort(key=lambda d: d["confidence"], reverse=True)
            merge_dist = config.CAR_NUMBER_MERGE_DISTANCE
            selected_centers = [YOLODetector._car_center(d) for d in selected]

            for det in remaining:
                cx, cy = YOLODetector._car_center(det)
                too_close = False
                for sc in selected_centers:
                    dist = ((cx - sc[0]) ** 2 + (cy - sc[1]) ** 2) ** 0.5
                    if dist < merge_dist:
                        too_close = True
                        break
                if not too_close:
                    selected.append(det)
                    selected_centers.append((cx, cy))

        return selected
