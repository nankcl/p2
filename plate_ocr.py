import os
import re
import logging
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np

import config

logger = logging.getLogger(__name__)


class PaddlePlateOCR:
    """OCR helper for reading digits inside car_number bounding boxes."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.ocr = None
        self.init_error = None

        self.fast_accept_score = float(getattr(config, "PLATE_OCR_FAST_ACCEPT_SCORE", 0.82))
        self.use_extra_variants = bool(getattr(config, "PLATE_OCR_USE_EXTRA_VARIANTS", True))
        self.use_color_variants = bool(getattr(config, "PLATE_OCR_USE_COLOR_VARIANTS", True))
        self.roi_pad_ratio = float(getattr(config, "PLATE_ROI_PAD_RATIO", 0.08))

        if not self.enabled:
            return

        try:
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
            from paddleocr import PaddleOCR

            self.ocr = PaddleOCR(
                lang="en",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                device="cpu",
                enable_mkldnn=False,
                enable_hpi=False,
                enable_cinn=False,
                text_detection_model_name="PP-OCRv5_mobile_det",
                text_recognition_model_name="en_PP-OCRv5_mobile_rec",
            )
        except Exception as exc:
            self.init_error = str(exc)
            self.enabled = False

    def is_ready(self):
        return self.enabled and self.ocr is not None

    def _clip_bbox(self, frame, bbox):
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

    def extract_roi(self, frame, bbox):
        clipped = self._clip_bbox(frame, bbox)
        if clipped is None:
            return None

        x1, y1, x2, y2 = clipped
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return None
        return roi

    def score_roi_quality(self, roi_bgr):
        if roi_bgr is None or roi_bgr.size == 0:
            return 0.0

        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        contrast = float(gray.std())

        sharp_n = min(1.0, lap_var / 160.0)
        contrast_n = min(1.0, contrast / 64.0)
        return (0.65 * sharp_n + 0.35 * contrast_n) * 100.0

    def extract_roi_with_quality(self, frame, bbox):
        roi = self.extract_roi(frame, bbox)
        if roi is None:
            return None, 0.0
        return roi, self.score_roi_quality(roi)

    def fuse_roi(self, current_roi, history_rois, alpha=0.65):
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

    def _sharpen(self, img_bgr):
        blur = cv2.GaussianBlur(img_bgr, (0, 0), 1.0)
        return cv2.addWeighted(img_bgr, 1.55, blur, -0.55, 0)

    def _build_fast_variants(self, roi_bgr):
        up2 = cv2.resize(roi_bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        up3 = cv2.resize(roi_bgr, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)

        gray = cv2.cvtColor(up2, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        clahe_bgr = cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)

        sharp = self._sharpen(up3)

        return [("orig_up2", up2), ("clahe", clahe_bgr), ("sharp_up3", sharp)]

    def _build_extra_variants(self, roi_bgr):
        up = cv2.resize(roi_bgr, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        _, th_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th_inv = cv2.bitwise_not(th_otsu)

        return [
            ("otsu", cv2.cvtColor(th_otsu, cv2.COLOR_GRAY2BGR)),
            ("otsu_inv", cv2.cvtColor(th_inv, cv2.COLOR_GRAY2BGR)),
        ]

    def _build_color_variants(self, roi_bgr):
        up = cv2.resize(roi_bgr, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)

        b, g, r = cv2.split(up)
        rg = cv2.subtract(r, g)
        rb = cv2.subtract(r, b)

        rg_eq = cv2.normalize(rg, None, 0, 255, cv2.NORM_MINMAX)
        rb_eq = cv2.normalize(rb, None, 0, 255, cv2.NORM_MINMAX)

        _, rg_th = cv2.threshold(rg_eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, rb_th = cv2.threshold(rb_eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
        a = lab[:, :, 1]
        a_eq = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX)
        _, a_th = cv2.threshold(a_eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        return [
            ("rg_diff", cv2.cvtColor(rg_eq, cv2.COLOR_GRAY2BGR)),
            ("rb_diff", cv2.cvtColor(rb_eq, cv2.COLOR_GRAY2BGR)),
            ("rg_otsu", cv2.cvtColor(rg_th, cv2.COLOR_GRAY2BGR)),
            ("rb_otsu", cv2.cvtColor(rb_th, cv2.COLOR_GRAY2BGR)),
            ("lab_a_otsu", cv2.cvtColor(a_th, cv2.COLOR_GRAY2BGR)),
        ]

    def _run_ocr(self, image_bgr) -> List[Tuple[str, float]]:
        out = []
        try:
            results = self.ocr.predict(image_bgr)
        except Exception:
            return out

        for item in results or []:
            texts = item.get("rec_texts") or []
            scores = item.get("rec_scores") or []
            if len(scores) < len(texts):
                scores = list(scores) + [0.0] * (len(texts) - len(scores))

            for text, score in zip(texts, scores):
                digits = re.sub(r"\D+", "", str(text))
                if not digits:
                    continue
                out.append((digits, float(score)))
        return out

    def _merge_best(self, best: Dict[str, float], ocr_out):
        for digits, score in ocr_out:
            if score > best.get(digits, 0.0):
                best[digits] = score

    def recognize_candidates_from_roi(self, roi, mode="full"):
        if not self.is_ready() or roi is None or roi.size == 0:
            return []

        best: Dict[str, float] = {}

        for _, variant in self._build_fast_variants(roi):
            self._merge_best(best, self._run_ocr(variant))

        top_score = max(best.values()) if best else 0.0
        if top_score >= self.fast_accept_score:
            return sorted(best.items(), key=lambda x: (-x[1], -len(x[0]), x[0]))

        fast_mode = str(mode).lower() == "fast"
        use_extra = self.use_extra_variants and not (
            fast_mode and bool(getattr(config, "PLATE_FAST_DISABLE_EXTRA", True))
        )
        use_color = self.use_color_variants and not (
            fast_mode and bool(getattr(config, "PLATE_FAST_DISABLE_COLOR", True))
        )

        if use_extra:
            for _, variant in self._build_extra_variants(roi):
                self._merge_best(best, self._run_ocr(variant))

        # Red digits on yellow panel need color-separation fallback.
        if use_color and (not best or max(best.values()) < 0.70):
            for _, variant in self._build_color_variants(roi):
                self._merge_best(best, self._run_ocr(variant))

        return sorted(best.items(), key=lambda x: (-x[1], -len(x[0]), x[0]))

    def recognize_candidates(self, frame, bbox):
        roi = self.extract_roi(frame, bbox)
        if roi is None:
            return []
        return self.recognize_candidates_from_roi(roi)

    def recognize_digits(self, frame, bbox):
        cands = self.recognize_candidates(frame, bbox)
        if not cands:
            return "", 0.0
        return cands[0]


def create_plate_ocr(enabled: bool = True):
    """
    根据配置创建车牌 OCR 实例。
    
    参数:
        enabled: 是否启用 OCR
        
    返回:
        OCR 实例 (PaddlePlateOCR 或 QwenVLOCR)
    """
    engine = getattr(config, "PLATE_OCR_ENGINE", "paddle").lower()
    
    if engine == "qwen_vl":
        try:
            from qwen_vl_ocr import QwenVLOCR
            ocr = QwenVLOCR(enabled=enabled)
            if ocr.is_ready():
                logger.info("使用 Qwen VL OCR 引擎")
                return ocr
            else:
                logger.warning(f"Qwen VL OCR 初始化失败: {ocr.init_error}, 尝试降级到 PaddleOCR")
        except ImportError as exc:
            logger.warning(f"Qwen VL OCR 模块导入失败: {exc}, 尝试降级到 PaddleOCR")
    
    logger.info("使用 PaddleOCR 引擎")
    return PaddlePlateOCR(enabled=enabled)


