"""
Qwen3-VL-Plus 车牌识别模块
使用 OpenAI 兼容 API 调用 Qwen 视觉语言模型进行车牌识别。
"""
import os
import re
import base64
import logging
import time
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np

import config

logger = logging.getLogger(__name__)


class QwenVLOCR:
    """Qwen3-VL-Plus 车牌识别器"""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.client = None
        self.init_error = None

        self.api_key = os.environ.get("OPENAI_API_KEY", "")
        self.base_url = getattr(config, "QWEN_VL_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.model = getattr(config, "QWEN_VL_MODEL", "qwen-vl-plus")
        self.timeout = getattr(config, "QWEN_VL_TIMEOUT", 30)
        self.max_retries = getattr(config, "QWEN_VL_MAX_RETRIES", 3)

        self.roi_pad_ratio = float(getattr(config, "PLATE_ROI_PAD_RATIO", 0.08))

        if not self.enabled:
            return

        if not self.api_key:
            self.init_error = "OPENAI_API_KEY 环境变量未设置"
            self.enabled = False
            logger.warning(self.init_error)
            return

        try:
            from openai import OpenAI
            import httpx
            logging.getLogger("httpx").setLevel(logging.WARNING)
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
            )
            logger.info(f"Qwen VL OCR 初始化成功: model={self.model}, base_url={self.base_url}")
        except ImportError:
            self.init_error = "openai 库未安装，请运行: pip install openai"
            self.enabled = False
            logger.error(self.init_error)
        except Exception as exc:
            self.init_error = str(exc)
            self.enabled = False
            logger.error(f"Qwen VL OCR 初始化失败: {exc}")

    def is_ready(self) -> bool:
        return self.enabled and self.client is not None

    def _clip_bbox(self, frame: np.ndarray, bbox: tuple) -> Optional[tuple]:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = frame.shape[:2]

        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        pad_x = int(bw * self.roi_pad_ratio)
        pad_y = int(bh * self.roi_pad_ratio)

        x1 = max(0, min(x1 - pad_x, w - 1))
        x2 = max(0, min(x2 + pad_x, w))
        y1 = max(0, min(y1 - pad_y, h - 1))
        y2 = max(0, min(y2 + pad_y, h))

        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    def extract_roi(self, frame: np.ndarray, bbox: tuple) -> Optional[np.ndarray]:
        clipped = self._clip_bbox(frame, bbox)
        if clipped is None:
            return None

        x1, y1, x2, y2 = clipped
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return None
        return roi

    def score_roi_quality(self, roi_bgr: np.ndarray) -> float:
        if roi_bgr is None or roi_bgr.size == 0:
            return 0.0

        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        contrast = float(gray.std())

        sharp_n = min(1.0, lap_var / 160.0)
        contrast_n = min(1.0, contrast / 64.0)
        return (0.65 * sharp_n + 0.35 * contrast_n) * 100.0

    def extract_roi_with_quality(self, frame: np.ndarray, bbox: tuple) -> Tuple[Optional[np.ndarray], float]:
        roi = self.extract_roi(frame, bbox)
        if roi is None:
            return None, 0.0
        return roi, self.score_roi_quality(roi)

    def _encode_image_to_base64(self, image_bgr: np.ndarray) -> str:
        success, buffer = cv2.imencode('.jpg', image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not success:
            raise ValueError("图像编码失败")
        return base64.b64encode(buffer).decode('utf-8')

    def _call_api(self, image_base64: str, prompt: str) -> Optional[str]:
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{image_base64}"
                                    }
                                },
                                {
                                    "type": "text",
                                    "text": prompt
                                }
                            ]
                        }
                    ],
                    max_tokens=50,
                )
                return response.choices[0].message.content
            except Exception as exc:
                if attempt < self.max_retries - 1:
                    wait_time = (attempt + 1) * 2
                    logger.warning(f"Qwen VL API 调用失败 (尝试 {attempt + 1}/{self.max_retries}): {exc}, {wait_time}秒后重试")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Qwen VL API 调用失败，已达到最大重试次数: {exc}")
                    return None
        return None

    def recognize_candidates_from_roi(self, roi: np.ndarray, mode: str = "full") -> List[Tuple[str, float]]:
        if not self.is_ready() or roi is None or roi.size == 0:
            return []

        try:
            image_base64 = self._encode_image_to_base64(roi)
        except Exception as exc:
            logger.error(f"图像编码失败: {exc}")
            return []

        prompt = (
            "这是一张矿用车牌号码的图片。"
            "请仔细观察图片中的数字，直接输出你看到的数字，不要输出任何其他内容。"
            "如果看不清，请输出你最有把握的数字。"
            "只输出数字，不要输出任何解释或标点符号。"
        )

        response_text = self._call_api(image_base64, prompt)
        if response_text is None:
            return []

        digits = re.sub(r'\D+', '', response_text)
        if not digits:
            return []

        return [(digits, 0.95)]

    def recognize_candidates(self, frame: np.ndarray, bbox: tuple) -> List[Tuple[str, float]]:
        roi = self.extract_roi(frame, bbox)
        if roi is None:
            return []
        return self.recognize_candidates_from_roi(roi)

    def recognize_digits(self, frame: np.ndarray, bbox: tuple) -> Tuple[str, float]:
        cands = self.recognize_candidates(frame, bbox)
        if not cands:
            return "", 0.0
        return cands[0]

    def fuse_roi(self, current_roi: np.ndarray, history_rois: List[np.ndarray], alpha: float = 0.65) -> Optional[np.ndarray]:
        if current_roi is None or current_roi.size == 0:
            return None
        if not history_rois:
            return current_roi

        h, w = current_roi.shape[:2]
        aligned = []
        for roi in history_rois:
            if roi is None or roi.size == 0:
                continue
            if roi.shape[:2] != (h, w):
                roi = cv2.resize(roi, (w, h), interpolation=cv2.INTER_CUBIC)
            aligned.append(roi)

        if not aligned:
            return current_roi

        hist_mean = np.mean(np.stack(aligned, axis=0), axis=0).astype(np.float32)
        cur = current_roi.astype(np.float32)
        fused = cv2.addWeighted(cur, float(alpha), hist_mean, float(1.0 - alpha), 0.0)
        return np.clip(fused, 0, 255).astype(np.uint8)
