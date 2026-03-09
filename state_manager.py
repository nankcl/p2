import logging
from collections import deque
from dataclasses import dataclass, field

import config
from utils import (
    compute_iou,
    compute_iomin,
    bbox_center,
    euclidean_distance,
    point_in_roi,
    frame_to_time,
    format_timestamp,
)

logger = logging.getLogger(__name__)


CONFUSION_PAIRS = {
    ("5", "6"),
    ("6", "5"),
    ("0", "8"),
    ("8", "0"),
    ("1", "7"),
    ("7", "1"),
    ("2", "3"),
    ("3", "2"),
}


@dataclass
class Truck:
    track_id: int
    first_seen_time: float
    last_seen_time: float
    first_seen_frame: int
    last_seen_frame: int
    bbox: tuple = (0, 0, 0, 0)
    center: tuple = (0, 0)

    is_dumping: bool = False
    dump_start_time: float = 0.0
    dump_start_frame: int = 0
    dump_records: list = field(default_factory=list)

    tilted_count: int = 0
    horizontal_count: int = 0
    no_bucket_count: int = 0
    lost_frames: int = 0
    merged_from: list = field(default_factory=list)


class StateManager:
    def __init__(self, roi_polygon, fps=25):
        self.roi_polygon = roi_polygon
        self.fps = fps

        self.active_trucks = {}
        self.finished_trucks = []
        self.recently_lost = {}
        self.current_bucket_matches = {}

        self._next_virtual_track_id = 1_000_000
        self._next_bucket_plate_index = 1
        self._last_bucket_seen_frame = -10_000

    def update_tracked_trucks(self, tracked_results, frame_idx):
        current_time = frame_to_time(frame_idx, self.fps)
        seen_ids = set()

        for tr in tracked_results:
            track_id = tr["track_id"]
            bbox = tr["bbox"]
            center = tr["center"]
            seen_ids.add(track_id)

            if not point_in_roi(center, self.roi_polygon):
                continue

            if track_id in self.active_trucks:
                truck = self.active_trucks[track_id]
                truck.last_seen_time = current_time
                truck.last_seen_frame = frame_idx
                truck.bbox = bbox
                truck.center = center
                truck.lost_frames = 0
            else:
                merged_truck = self._check_id_switch(center, current_time)
                if merged_truck is not None:
                    old_id = merged_truck.track_id
                    merged_truck.merged_from.append(old_id)
                    merged_truck.track_id = track_id
                    merged_truck.last_seen_time = current_time
                    merged_truck.last_seen_frame = frame_idx
                    merged_truck.bbox = bbox
                    merged_truck.center = center
                    merged_truck.lost_frames = 0
                    self.active_trucks[track_id] = merged_truck
                    logger.info(
                        f"ID switch merged: {old_id} -> {track_id} @ {format_timestamp(current_time)}"
                    )
                else:
                    truck = Truck(
                        track_id=track_id,
                        first_seen_time=current_time,
                        last_seen_time=current_time,
                        first_seen_frame=frame_idx,
                        last_seen_frame=frame_idx,
                        bbox=bbox,
                        center=center,
                    )
                    self._init_plate_fields(truck, default_plate=f"{config.DEFAULT_PLATE_PREFIX}{track_id}")
                    self.active_trucks[track_id] = truck
                    logger.info(
                        f"Truck enter: ID={track_id} @ {format_timestamp(current_time)} "
                        f"pos=({center[0]:.0f}, {center[1]:.0f})"
                    )

        for tid in list(self.active_trucks.keys()):
            if tid not in seen_ids:
                self.active_trucks[tid].lost_frames += 1

    def update_plate_numbers(self, tracked_results, frame, ocr_reader, frame_idx, bucket_detections=None):
        if ocr_reader is None or not ocr_reader.is_ready():
            return

        min_quality = float(getattr(config, "PLATE_OCR_MIN_QUALITY", 0.0))

        bucket_count = len(bucket_detections) if bucket_detections is not None else 0
        if bucket_count > 0:
            self._last_bucket_seen_frame = frame_idx

        ocr_mode = "full"
        if bool(getattr(config, "PLATE_FAST_WHEN_NO_BUCKET", True)):
            recovery_frames = int(getattr(config, "PLATE_FAST_RECOVERY_FRAMES", 120))
            if frame_idx - getattr(self, "_last_bucket_seen_frame", -10_000) > recovery_frames:
                ocr_mode = "fast"

        interval_scale = int(getattr(config, "PLATE_FAST_INTERVAL_SCALE", 3)) if ocr_mode == "fast" else 1
        warmup_frames = int(getattr(config, "PLATE_OCR_NEW_TRUCK_FULL_FRAMES", 180))

        for tr in tracked_results:
            tid = tr["track_id"]
            truck = self.active_trucks.get(tid)
            if truck is None or getattr(truck, "is_virtual", False):
                continue

            truck_age = frame_idx - int(getattr(truck, "first_seen_frame", frame_idx))
            truck_ocr_mode = "full" if truck_age <= warmup_frames else ocr_mode

            interval = config.PLATE_OCR_INTERVAL_LOCKED if truck.plate_locked else config.PLATE_OCR_INTERVAL
            if truck_ocr_mode == "fast":
                interval = max(1, int(interval * max(1, interval_scale)))
            last_ocr_frame = getattr(truck, "last_plate_ocr_frame", -10_000)
            if frame_idx - last_ocr_frame < interval:
                continue

            truck.last_plate_ocr_frame = frame_idx

            roi, quality = ocr_reader.extract_roi_with_quality(frame, tr["bbox"])
            if roi is None:
                continue

            truck.plate_roi_history.append((roi, float(quality)))

            hard_min_quality = float(getattr(config, "PLATE_OCR_HARD_MIN_QUALITY", 10.0))
            if quality < hard_min_quality:
                if config.PLATE_LOG_VERBOSE:
                    logger.info(f"Plate skip very-low-quality: ID={tid} q={quality:.1f}<{hard_min_quality:.1f}")
                continue
            if quality < min_quality and config.PLATE_LOG_VERBOSE:
                logger.info(f"Plate weak-quality: ID={tid} q={quality:.1f}<{min_quality:.1f}")

            candidates = ocr_reader.recognize_candidates_from_roi(roi, mode=truck_ocr_mode)
            merged_scores = {digits: float(score) for digits, score in candidates}
            top_score = candidates[0][1] if candidates else 0.0

            fusion_hi = float(getattr(config, "PLATE_FUSION_TRIGGER_SCORE", 0.72))
            fusion_lo = float(getattr(config, "PLATE_FUSION_TRIGGER_MIN_SCORE", 0.20))
            min_hist = int(getattr(config, "PLATE_FUSION_MIN_HISTORY", 3))
            fusion_gap = int(getattr(config, "PLATE_FUSION_MIN_GAP", 20))
            last_fusion_frame = getattr(truck, "last_plate_fusion_frame", -10_000)

            use_fusion = (
                bool(getattr(config, "PLATE_OCR_USE_TEMPORAL_FUSION", True))
                and not (truck_ocr_mode == "fast" and bool(getattr(config, "PLATE_FAST_DISABLE_FUSION", True)))
                and min_hist > 0
                and len(truck.plate_roi_history) >= min_hist
                and quality <= float(getattr(config, "PLATE_FUSION_TRIGGER_QUALITY", 42.0))
                and fusion_lo <= top_score < fusion_hi
                and frame_idx - last_fusion_frame >= fusion_gap
            )
            if use_fusion:
                hist = sorted(truck.plate_roi_history, key=lambda x: x[1], reverse=True)
                hist_rois = [r for r, _ in hist[:min_hist]]
                fused = ocr_reader.fuse_roi(
                    roi,
                    hist_rois,
                    alpha=float(getattr(config, "PLATE_FUSION_BLEND_ALPHA", 0.65)),
                )
                truck.last_plate_fusion_frame = frame_idx
                for digits, score in ocr_reader.recognize_candidates_from_roi(fused, mode=truck_ocr_mode):
                    if score > merged_scores.get(digits, 0.0):
                        merged_scores[digits] = float(score)

            if not merged_scores:
                continue

            quality_factor = 0.72 + 0.28 * min(1.0, max(0.0, float(quality) / 100.0))
            weak_min_score = float(getattr(config, "PLATE_OCR_WEAK_MIN_SCORE", 0.14))
            accepted = []
            weak_candidates = []
            for digits, score in sorted(merged_scores.items(), key=lambda x: (-x[1], -len(x[0]), x[0])):
                if len(digits) < config.PLATE_OCR_MIN_DIGITS:
                    continue
                score_adj = float(score) * quality_factor
                if not self._is_plausible_plate_digits(digits, score_adj):
                    continue
                if score_adj >= config.PLATE_OCR_MIN_SCORE:
                    accepted.append((digits, score_adj))
                elif score_adj >= weak_min_score:
                    weak_candidates.append((digits, score_adj))

            if not accepted:
                if weak_candidates:
                    truck.plate_weak_obs.append(weak_candidates[0])
                continue

            obs_digits, obs_score = accepted[0]
            truck.plate_recent_obs.append((obs_digits, obs_score))

            best_plate, best_total, best_support, second_total = self._resolve_plate_from_window(
                truck.plate_recent_obs
            )
            if best_plate is None:
                continue

            old_plate = getattr(truck, "plate_number", "")
            old_score = float(getattr(truck, "plate_confidence", 0.0))

            enough_support = (
                best_support >= config.PLATE_WINDOW_MIN_SUPPORT
                or best_total >= config.PLATE_WINDOW_MIN_TOTAL
                or obs_score >= config.PLATE_WINDOW_STRONG_SCORE
            )
            if not enough_support:
                continue

            if truck.plate_locked and old_plate and best_plate != old_plate:
                if old_score <= 0:
                    continue

                unlock_ratio = float(getattr(config, "PLATE_UNLOCK_RATIO", 1.25))
                if self._plate_similarity(old_plate, best_plate) >= 0.70:
                    unlock_ratio = max(unlock_ratio, float(getattr(config, "PLATE_UNLOCK_RATIO_CONFUSION", 1.8)))

                if best_total < old_score * unlock_ratio:
                    if config.PLATE_LOG_VERBOSE:
                        logger.info(
                            f"Plate keep-locked: ID={tid} locked={old_plate} challenger={best_plate} "
                            f"challenger_total={best_total:.3f} locked_total={old_score:.3f} ratio={unlock_ratio:.2f}"
                        )
                    continue

            changed = old_plate != best_plate
            if changed or (not truck.plate_locked and best_total > old_score):
                truck.plate_number = best_plate
                truck.plate_confidence = best_total

            margin = best_total - second_total
            if (
                not truck.plate_locked
                and best_support >= config.PLATE_LOCK_MIN_SUPPORT
                and best_total >= config.PLATE_LOCK_MIN_TOTAL
                and margin >= 0.35
            ):
                truck.plate_locked = True
                if changed or config.PLATE_LOG_VERBOSE:
                    logger.info(
                        f"Plate locked: ID={tid} plate={best_plate} total={best_total:.3f} "
                        f"support={best_support} margin={margin:.3f}"
                    )
            else:
                if changed:
                    logger.info(
                        f"Plate update: ID={tid} plate={best_plate} total={best_total:.3f} support={best_support}"
                    )
                elif config.PLATE_LOG_VERBOSE:
                    logger.info(
                        f"Plate vote: ID={tid} plate={best_plate} total={best_total:.3f} support={best_support}"
                    )
    def _check_id_switch(self, new_center, current_time):
        best_match = None
        best_dist = float("inf")
        match_old_id = None

        for old_id, old_truck in list(self.recently_lost.items()):
            if getattr(old_truck, "is_virtual", False):
                continue
            dist = euclidean_distance(new_center, old_truck.center)
            time_gap = current_time - old_truck.last_seen_time
            if dist < config.ID_SWITCH_DISTANCE and time_gap < config.ID_SWITCH_TIME and dist < best_dist:
                best_dist = dist
                best_match = old_truck
                match_old_id = old_id

        if best_match is not None:
            del self.recently_lost[match_old_id]
            self.active_trucks.pop(match_old_id, None)
            return best_match

        for tid, truck in list(self.active_trucks.items()):
            if getattr(truck, "is_virtual", False):
                continue
            if truck.lost_frames > 0:
                dist = euclidean_distance(new_center, truck.center)
                time_gap = current_time - truck.last_seen_time
                if dist < config.ID_SWITCH_DISTANCE and time_gap < config.ID_SWITCH_TIME and dist < best_dist:
                    best_dist = dist
                    best_match = truck
                    match_old_id = tid

        if best_match is not None:
            del self.active_trucks[match_old_id]
            return best_match

        return None

    def match_buckets_to_trucks(self, bucket_detections, frame_idx):
        self.current_bucket_matches = {}
        matched_trucks = set()
        current_time = frame_to_time(frame_idx, self.fps)

        for b_idx, b_det in enumerate(bucket_detections):
            b_bbox = b_det["bbox"]
            b_center = bbox_center(b_bbox)
            b_class_id = b_det["class_id"]

            best_tid = None
            best_score = 0.0

            max_lost_for_real = int(getattr(config, "BUCKET_REAL_TRUCK_MAX_LOST", 15))
            create_virtual_min_score = float(getattr(config, "BUCKET_CREATE_VIRTUAL_MIN_SCORE", 0.10))

            for tid, truck in self.active_trucks.items():
                is_virtual = bool(getattr(truck, "is_virtual", False))
                if truck.lost_frames > config.LOST_FRAME_THRESHOLD:
                    continue
                if (not is_virtual) and truck.lost_frames > max_lost_for_real:
                    continue

                t_bbox = truck.bbox
                center_dist = euclidean_distance(b_center, truck.center)
                if center_dist > config.MAX_BUCKET_TRUCK_CENTER_DISTANCE:
                    continue

                iou = compute_iou(b_bbox, t_bbox)
                iomin = compute_iomin(b_bbox, t_bbox)

                if iou >= config.IOU_MATCH_THRESHOLD:
                    score = iou
                elif iomin >= config.IOMIN_MATCH_THRESHOLD:
                    score = iomin * 0.8
                else:
                    score = max(0, 1.0 - center_dist / config.CENTER_DIST_MAX) * 0.5

                if (not is_virtual) and truck.lost_frames > 0:
                    decay = 1.0 - (truck.lost_frames / max(1, max_lost_for_real + 1))
                    score *= max(0.35, decay)

                if score > best_score:
                    best_score = score
                    best_tid = tid

            if best_tid is None or best_score <= create_virtual_min_score:
                best_tid = self._get_or_create_virtual_truck_for_bucket(b_bbox, b_center, current_time, frame_idx)

            self.current_bucket_matches[b_idx] = best_tid
            matched_trucks.add(best_tid)

            truck = self.active_trucks[best_tid]
            if getattr(truck, "is_virtual", False):
                truck.last_seen_time = current_time
                truck.last_seen_frame = frame_idx
                truck.bbox = b_bbox
                truck.center = b_center
                truck.lost_frames = 0
            elif truck.lost_frames > 0:
                # Keep real track alive when car_number box is briefly missing.
                truck.last_seen_time = current_time
                truck.last_seen_frame = frame_idx
                truck.center = b_center
                truck.lost_frames = 0

            if b_class_id == config.CLS_BUCKET_TILTED:
                truck.tilted_count += 1
                truck.horizontal_count = 0
                truck.no_bucket_count = 0
            elif b_class_id == config.CLS_BUCKET_HORIZONTAL:
                truck.horizontal_count += 1
                truck.tilted_count = 0
                truck.no_bucket_count = 0

        for tid, truck in self.active_trucks.items():
            if tid not in matched_trucks and truck.lost_frames == 0:
                truck.no_bucket_count += 1
                if truck.no_bucket_count > config.NO_BUCKET_DECAY_THRESHOLD:
                    truck.tilted_count = max(0, truck.tilted_count - 1)
                    truck.horizontal_count = max(0, truck.horizontal_count - 1)

    def update_dump_states(self, frame_idx):
        current_time = frame_to_time(frame_idx, self.fps)

        for tid, truck in self.active_trucks.items():
            if not truck.is_dumping:
                if truck.tilted_count >= config.TILTED_FRAME_THRESHOLD:
                    truck.is_dumping = True
                    truck.dump_start_time = current_time
                    truck.dump_start_frame = frame_idx
                    truck.horizontal_count = 0
                    round_num = len(truck.dump_records) + 1
                    logger.info(f"Dump start: ID={tid} round={round_num} @ {format_timestamp(current_time)}")
            else:
                if truck.horizontal_count >= config.HORIZONTAL_FRAME_THRESHOLD:
                    duration = current_time - truck.dump_start_time
                    truck.dump_records.append((truck.dump_start_time, current_time, duration))
                    truck.is_dumping = False
                    truck.tilted_count = 0
                    logger.info(
                        f"Dump end: ID={tid} round={len(truck.dump_records)} @ "
                        f"{format_timestamp(current_time)} duration={duration:.1f}s"
                    )

    def check_lost_trucks(self, frame_idx):
        current_time = frame_to_time(frame_idx, self.fps)

        for tid in list(self.active_trucks.keys()):
            truck = self.active_trucks[tid]
            if truck.lost_frames >= config.LOST_FRAME_THRESHOLD:
                self._try_finalize_plate_for_leave(truck, reason="leave")
                if truck.is_dumping:
                    duration = truck.last_seen_time - truck.dump_start_time
                    truck.dump_records.append((truck.dump_start_time, truck.last_seen_time, duration))
                    truck.is_dumping = False
                    logger.info(f"Auto close dump on leave: ID={tid} duration={duration:.1f}s")

                keep_record = not self._should_discard_virtual(truck)
                if keep_record:
                    self.finished_trucks.append(truck)

                del self.active_trucks[tid]

                if not getattr(truck, "is_virtual", False):
                    self.recently_lost[tid] = truck

                if keep_record:
                    total_dumps = len(truck.dump_records)
                    logger.info(
                        f"Truck leave: ID={tid} @ {format_timestamp(truck.last_seen_time)} dumps={total_dumps}"
                        + (f" merged_from={truck.merged_from}" if truck.merged_from else "")
                    )

        cutoff_time = current_time - config.ID_SWITCH_TIME * 2
        expired = [tid for tid, t in self.recently_lost.items() if t.last_seen_time < cutoff_time]
        for tid in expired:
            del self.recently_lost[tid]
    def finalize(self):
        for tid in list(self.active_trucks.keys()):
            truck = self.active_trucks[tid]
            self._try_finalize_plate_for_leave(truck, reason="finalize")
            if truck.is_dumping:
                duration = truck.last_seen_time - truck.dump_start_time
                truck.dump_records.append((truck.dump_start_time, truck.last_seen_time, duration))
                truck.is_dumping = False
                logger.info(f"Auto close dump at video end: ID={tid} duration={duration:.1f}s")

            if not self._should_discard_virtual(truck):
                self.finished_trucks.append(truck)
                logger.info(f"Archive truck at end: ID={tid} dumps={len(truck.dump_records)}")

        self.active_trucks.clear()
    def get_all_trucks(self):
        return self.finished_trucks + list(self.active_trucks.values())

    def _init_plate_fields(self, truck, default_plate):
        truck.plate_number = default_plate
        truck.plate_confidence = 0.0
        truck.last_plate_ocr_frame = -10_000
        truck.last_plate_fusion_frame = -10_000
        truck.plate_recent_obs = deque(maxlen=config.PLATE_WINDOW_SIZE)
        truck.plate_weak_obs = deque(maxlen=getattr(config, "PLATE_WEAK_WINDOW_SIZE", 20))
        truck.plate_roi_history = deque(maxlen=getattr(config, "PLATE_ROI_HISTORY_SIZE", 6))
        truck.plate_locked = False
        truck.is_virtual = False

    def _create_virtual_truck(self, b_bbox, b_center, current_time, frame_idx):
        track_id = self._next_virtual_track_id
        self._next_virtual_track_id += 1

        plate = f"{config.DEFAULT_BUCKET_PREFIX}{self._next_bucket_plate_index:04d}"
        self._next_bucket_plate_index += 1

        truck = Truck(
            track_id=track_id,
            first_seen_time=current_time,
            last_seen_time=current_time,
            first_seen_frame=frame_idx,
            last_seen_frame=frame_idx,
            bbox=b_bbox,
            center=b_center,
        )
        self._init_plate_fields(truck, default_plate=plate)
        truck.is_virtual = True
        truck.plate_confidence = 1.0

        self.active_trucks[track_id] = truck
        logger.info(f"Create virtual truck from bucket: ID={track_id} plate={plate}")
        return track_id

    def _get_or_create_virtual_truck_for_bucket(self, b_bbox, b_center, current_time, frame_idx):
        best_tid = None
        best_dist = float("inf")

        for tid, truck in self.active_trucks.items():
            if not getattr(truck, "is_virtual", False):
                continue
            if truck.lost_frames > config.LOST_FRAME_THRESHOLD:
                continue
            dist = euclidean_distance(b_center, truck.center)
            if dist < config.VIRTUAL_TRUCK_MATCH_DISTANCE and dist < best_dist:
                best_tid = tid
                best_dist = dist

        if best_tid is not None:
            return best_tid

        return self._create_virtual_truck(b_bbox, b_center, current_time, frame_idx)

    def _is_default_plate(self, truck):
        p = str(getattr(truck, "plate_number", "") or "")
        return (not p) or p.startswith(config.DEFAULT_PLATE_PREFIX)

    def _should_discard_virtual(self, truck):
        if not getattr(truck, "is_virtual", False):
            return False
        if len(getattr(truck, "dump_records", [])) > 0:
            return False
        min_life = float(getattr(config, "VIRTUAL_TRUCK_MIN_LIFE_SEC", 2.0))
        life = float(getattr(truck, "last_seen_time", 0.0)) - float(getattr(truck, "first_seen_time", 0.0))
        return life < min_life
    def _is_plausible_plate_digits(self, digits, score):
        if not digits:
            return False

        if bool(getattr(config, "PLATE_REJECT_ZERO_ZERO", True)) and digits == "00":
            return False

        if len(set(digits)) == 1 and float(score) < float(getattr(config, "PLATE_REJECT_REPEAT_LOW_SCORE", 0.62)):
            return False

        return True
    def _try_finalize_plate_for_leave(self, truck, reason="leave"):
        if getattr(truck, "is_virtual", False):
            return

        strong_obs = list(getattr(truck, "plate_recent_obs", []))
        weak_obs = list(getattr(truck, "plate_weak_obs", []))
        if not strong_obs and not weak_obs:
            return

        obs = strong_obs if strong_obs else weak_obs
        best_plate, best_total, best_support, _ = self._resolve_plate_from_window(obs)
        if not best_plate:
            return

        strongest_obs = max(float(s) for _, s in obs)
        if strong_obs:
            enough = (
                best_support >= int(getattr(config, "PLATE_FINALIZE_MIN_SUPPORT", 1))
                or best_total >= float(getattr(config, "PLATE_FINALIZE_MIN_TOTAL", 0.65))
                or strongest_obs >= float(getattr(config, "PLATE_FINALIZE_MIN_OBS_SCORE", 0.45))
            )
        else:
            enough = (
                best_support >= int(getattr(config, "PLATE_FINALIZE_WEAK_MIN_SUPPORT", 1))
                or best_total >= float(getattr(config, "PLATE_FINALIZE_WEAK_MIN_TOTAL", 0.35))
            )

        if not enough:
            return

        old_plate = getattr(truck, "plate_number", "")
        old_score = float(getattr(truck, "plate_confidence", 0.0))

        if (not self._is_default_plate(truck)) and best_total <= old_score:
            return

        truck.plate_number = best_plate
        truck.plate_confidence = max(old_score, best_total)

        if old_plate != best_plate:
            source = "strong" if strong_obs else "weak"
            logger.info(
                f"Plate finalize-{reason}: ID={truck.track_id} plate={best_plate} "
                f"total={best_total:.3f} support={best_support} source={source}"
            )
    def _char_sim(self, a, b):
        if a == b:
            return 1.0
        if (a, b) in CONFUSION_PAIRS:
            return 0.72
        return 0.0

    def _plate_similarity(self, p1, p2):
        if not p1 or not p2:
            return 0.0
        if len(p1) != len(p2):
            return 0.0
        return sum(self._char_sim(c1, c2) for c1, c2 in zip(p1, p2)) / len(p1)

    def _resolve_plate_from_window(self, obs_deque):
        if not obs_deque:
            return None, 0.0, 0, 0.0

        candidates = sorted({digits for digits, _ in obs_deque})
        scored = []
        for cand in candidates:
            total = 0.0
            support = 0
            for obs_digits, obs_score in obs_deque:
                sim = self._plate_similarity(cand, obs_digits)
                if sim <= 0:
                    continue
                total += float(obs_score) * sim
                if sim >= 0.70:
                    support += 1
            scored.append((cand, total, support))

        scored.sort(key=lambda x: (x[1], x[2]), reverse=True)
        best_plate, best_total, best_support = scored[0]
        second_total = scored[1][1] if len(scored) > 1 else 0.0
        return best_plate, best_total, best_support, second_total


