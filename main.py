import os
import sys
import csv
import argparse
import logging
import time

import cv2

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".ultralytics"))

import config
from detector import YOLODetector
from tracker import TruckTracker
from state_manager import StateManager
from plate_ocr import PaddlePlateOCR
from utils import load_roi, draw_debug_frame, format_timestamp, setup_logging

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Mining truck dump-event analysis")
    parser.add_argument("--video", type=str, default=config.VIDEO_PATH, help="Input video path")
    parser.add_argument("--model", type=str, default=config.MODEL_PATH, help="YOLO model path")
    parser.add_argument("--device", type=str, default=config.DEVICE, help="auto/cuda:0/cpu")
    parser.add_argument("--skip", type=int, default=config.FRAME_SKIP, help="Frame skip interval")
    parser.add_argument("--roi", type=str, default=config.ROI_JSON_PATH, help="ROI JSON path")
    parser.add_argument("--output", type=str, default=config.OUTPUT_DIR, help="Output directory")
    parser.add_argument("--no-debug-video", action="store_true", help="Disable debug video output")
    parser.add_argument("--max-frames", type=int, default=0, help="Maximum frames to process (0 = all)")
    return parser.parse_args()


def export_csv(trucks, output_path):
    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "track_id",
                "plate_number",
                "merged_ids",
                "arrive_time",
                "leave_time",
                "total_dumps",
                "dump_round",
                "dump_start",
                "dump_end",
                "duration_sec",
            ]
        )

        for truck in trucks:
            arrive = format_timestamp(truck.first_seen_time)
            leave = format_timestamp(truck.last_seen_time)
            merged = ";".join(str(m) for m in truck.merged_from) if truck.merged_from else ""
            plate_number = getattr(truck, "plate_number", f"{config.DEFAULT_PLATE_PREFIX}{truck.track_id}")
            total_dumps = len(truck.dump_records)

            if total_dumps == 0:
                writer.writerow(
                    [
                        truck.track_id,
                        plate_number,
                        merged,
                        arrive,
                        leave,
                        0,
                        0,
                        "",
                        "",
                        "",
                    ]
                )
            else:
                for i, (start, end, duration) in enumerate(truck.dump_records, 1):
                    writer.writerow(
                        [
                            truck.track_id,
                            plate_number,
                            merged,
                            arrive,
                            leave,
                            total_dumps,
                            i,
                            format_timestamp(start),
                            format_timestamp(end),
                            f"{duration:.1f}",
                        ]
                    )

    logger.info(f"CSV exported: {output_path}")


def run_analysis():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    log_file = os.path.join(args.output, "analysis.log")
    setup_logging(log_file, config.LOG_LEVEL)

    logger.info("=" * 60)
    logger.info("Mining truck dump-event analysis started")
    logger.info("=" * 60)

    roi_polygon = load_roi(args.roi)
    if roi_polygon is not None:
        logger.info(f"ROI loaded with {len(roi_polygon)} points")
    else:
        logger.warning("ROI not loaded, full frame will be used")

    if not os.path.exists(args.video):
        logger.error(f"Video file not found: {args.video}")
        sys.exit(1)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        logger.error(f"Failed to open video: {args.video}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = total_frames / fps if fps > 0 else 0

    logger.info(
        f"Video: {args.video} | size={width}x{height} | fps={fps:.1f} | "
        f"frames={total_frames} | duration={format_timestamp(duration_sec)}"
    )

    logger.info("Initializing detector...")
    detector = YOLODetector(model_path=args.model, device=args.device)

    logger.info("Initializing tracker...")
    tracker = TruckTracker(fps=int(fps))

    logger.info("Initializing state manager...")
    state_mgr = StateManager(roi_polygon=roi_polygon, fps=fps)

    logger.info("Initializing plate OCR...")
    plate_ocr = PaddlePlateOCR(enabled=config.ENABLE_PLATE_OCR)
    if not plate_ocr.is_ready():
        logger.warning(f"Plate OCR disabled or failed to initialize: {plate_ocr.init_error}")

    video_writer = None
    save_debug = config.SAVE_DEBUG_VIDEO and not args.no_debug_video
    if save_debug:
        debug_path = os.path.join(args.output, "debug_video.mp4")
        scale = config.DEBUG_VIDEO_SCALE
        out_w = int(width * scale)
        out_h = int(height * scale)
        out_fps = fps / args.skip if args.skip > 1 else fps
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(debug_path, fourcc, out_fps, (out_w, out_h))
        logger.info(f"Debug video: {debug_path} ({out_w}x{out_h} @ {out_fps:.1f}fps)")

    max_frames = args.max_frames if args.max_frames > 0 else total_frames
    frame_idx = 0
    processed = 0
    start_time = time.time()

    logger.info("Processing started...")

    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        if args.skip > 1 and (frame_idx % args.skip) != 0:
            continue

        processed += 1

        raw_detections = detector.detect(frame)
        filtered = detector.filter_detections(raw_detections)
        truck_dets, bucket_dets = detector.separate_detections(filtered)

        tracked_trucks = tracker.update(truck_dets)
        state_mgr.update_tracked_trucks(tracked_trucks, frame_idx)
        state_mgr.update_plate_numbers(tracked_trucks, frame, plate_ocr, frame_idx)

        state_mgr.match_buckets_to_trucks(bucket_dets, frame_idx)
        state_mgr.update_dump_states(frame_idx)
        state_mgr.check_lost_trucks(frame_idx)

        if save_debug and video_writer is not None:
            debug_frame = draw_debug_frame(
                frame,
                state_mgr.active_trucks,
                roi_polygon,
                bucket_dets,
                state_mgr.current_bucket_matches,
                frame_idx,
                fps,
            )
            small = cv2.resize(debug_frame, (out_w, out_h))
            video_writer.write(small)

        if processed % 500 == 0:
            elapsed = time.time() - start_time
            progress = frame_idx / max_frames * 100 if max_frames > 0 else 0
            fps_proc = processed / elapsed if elapsed > 0 else 0
            logger.info(
                f"Progress={progress:.1f}% frame={frame_idx}/{max_frames} "
                f"speed={fps_proc:.1f}fps active={len(state_mgr.active_trucks)} "
                f"finished={len(state_mgr.finished_trucks)}"
            )

    logger.info("Finishing...")

    state_mgr.finalize()
    cap.release()
    if video_writer is not None:
        video_writer.release()

    all_trucks = state_mgr.get_all_trucks()
    csv_path = os.path.join(args.output, "results.csv")
    export_csv(all_trucks, csv_path)

    total_elapsed = time.time() - start_time
    total_trucks = len(all_trucks)
    total_dump_rounds = sum(len(t.dump_records) for t in all_trucks)

    logger.info("=" * 60)
    logger.info("Analysis completed")
    logger.info("=" * 60)
    logger.info(f"Processed frames: {processed}")
    logger.info(f"Elapsed: {format_timestamp(total_elapsed)}")
    logger.info(f"Average speed: {processed / total_elapsed:.1f} fps" if total_elapsed > 0 else "Average speed: 0")
    logger.info(f"Total trucks: {total_trucks}")
    logger.info(f"Total dump rounds: {total_dump_rounds}")

    for truck in all_trucks:
        plate_number = getattr(truck, "plate_number", f"{config.DEFAULT_PLATE_PREFIX}{truck.track_id}")
        logger.info(
            f"Truck ID={truck.track_id} plate={plate_number} "
            f"arrive={format_timestamp(truck.first_seen_time)} "
            f"leave={format_timestamp(truck.last_seen_time)} dumps={len(truck.dump_records)}"
            + (f" merged_from={truck.merged_from}" if truck.merged_from else "")
        )
        for i, (s, e, d) in enumerate(truck.dump_records, 1):
            logger.info(f"  round={i} {format_timestamp(s)} ~ {format_timestamp(e)} ({d:.1f}s)")

    logger.info(f"CSV: {csv_path}")
    if save_debug:
        logger.info(f"Debug video: {os.path.join(args.output, 'debug_video.mp4')}")
    logger.info(f"Log: {log_file}")


if __name__ == "__main__":
    run_analysis()





