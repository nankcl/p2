import os

# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH_S = os.path.join(BASE_DIR, "runs2", "train2", "weights", "best.pt")
MODEL_PATH_N = os.path.join(BASE_DIR, "runs", "detect", "train3", "weights", "best.pt")
MODEL_PATH = MODEL_PATH_S

_video_candidates = [f for f in os.listdir(BASE_DIR) if f.lower().endswith(".mp4")]
VIDEO_PATH = os.path.join(BASE_DIR, _video_candidates[0]) if _video_candidates else os.path.join(BASE_DIR, "input.mp4")

OUTPUT_DIR = os.path.join(BASE_DIR, "output")
ROI_JSON_PATH = os.path.join(BASE_DIR, "roi.json")

# ============================================================
# Class IDs
# ============================================================
CLS_CAR_NUMBER = 0
CLS_BUCKET_TILTED = 1
CLS_BUCKET_HORIZONTAL = 2

CLASS_NAMES = {
    CLS_CAR_NUMBER: "car_number",
    CLS_BUCKET_TILTED: "bucket_tilted",
    CLS_BUCKET_HORIZONTAL: "bucket_horizontal",
}

# ============================================================
# Detection
# ============================================================
CONF_THRESHOLD = 0.4
IOU_NMS_THRESHOLD = 0.45
IMGSZ = 640
DEVICE = "auto"

# ============================================================
# Filtering
# ============================================================
MIN_BBOX_AREA = 500
MAX_BUCKET_TRUCK_CENTER_DISTANCE = 800

# ============================================================
# car_number deduplication
# ============================================================
CAR_NUMBER_MERGE_DISTANCE = 200

# ============================================================
# ByteTrack
# ============================================================
TRACK_THRESH = 0.25
TRACK_BUFFER = 30
MATCH_THRESH = 0.8

# ============================================================
# Bucket-truck matching
# ============================================================
IOU_MATCH_THRESHOLD = 0.3
IOMIN_MATCH_THRESHOLD = 0.5
CENTER_DIST_MAX = 300

# ============================================================
# Dump state machine
# ============================================================
TILTED_FRAME_THRESHOLD = 5
HORIZONTAL_FRAME_THRESHOLD = 5
NO_BUCKET_DECAY_THRESHOLD = 5

# ============================================================
# ID switch tolerance
# ============================================================
ID_SWITCH_DISTANCE = 80
ID_SWITCH_TIME = 2.0

# ============================================================
# Truck leave threshold
# ============================================================
LOST_FRAME_THRESHOLD = 30

# ============================================================
# Video output
# ============================================================
FRAME_SKIP = 1
SAVE_DEBUG_VIDEO = True
DEBUG_VIDEO_SCALE = 0.5
DEBUG_VIDEO_FPS = 25

# ============================================================
# Logging
# ============================================================
LOG_FILE = os.path.join(OUTPUT_DIR, "analysis.log")
LOG_LEVEL = "INFO"
PLATE_LOG_VERBOSE = False

# ============================================================
# Plate OCR / default numbering
# ============================================================
ENABLE_PLATE_OCR = True
PLATE_OCR_ENGINE = "qwen_vl"  # "paddle" or "qwen_vl"

# Qwen VL API configuration
QWEN_VL_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_VL_MODEL = "qwen-vl-plus"
QWEN_VL_TIMEOUT = 30
QWEN_VL_MAX_RETRIES = 3

PLATE_OCR_INTERVAL = 5
PLATE_OCR_INTERVAL_LOCKED = 20
PLATE_OCR_MIN_SCORE = 0.28
PLATE_OCR_MIN_DIGITS = 2

# OCR speed/accuracy balance
PLATE_OCR_FAST_ACCEPT_SCORE = 0.82
PLATE_OCR_USE_EXTRA_VARIANTS = True
PLATE_OCR_USE_TEMPORAL_FUSION = True
PLATE_OCR_USE_COLOR_VARIANTS = True
PLATE_ROI_PAD_RATIO = 0.08

# OCR image quality gate / temporal fusion
PLATE_OCR_MIN_QUALITY = 24.0
PLATE_ROI_HISTORY_SIZE = 6
PLATE_FUSION_MIN_HISTORY = 3
PLATE_FUSION_BLEND_ALPHA = 0.65
PLATE_FUSION_TRIGGER_SCORE = 0.72
PLATE_FUSION_TRIGGER_MIN_SCORE = 0.20
PLATE_FUSION_MIN_GAP = 20
PLATE_FUSION_TRIGGER_QUALITY = 42.0
PLATE_OCR_HARD_MIN_QUALITY = 8.0
PLATE_FINALIZE_MIN_TOTAL = 0.65
PLATE_FINALIZE_MIN_SUPPORT = 1
PLATE_FINALIZE_MIN_OBS_SCORE = 0.45
PLATE_OCR_WEAK_MIN_SCORE = 0.10
PLATE_WEAK_WINDOW_SIZE = 20
PLATE_FINALIZE_WEAK_MIN_TOTAL = 0.35
PLATE_FINALIZE_WEAK_MIN_SUPPORT = 1
PLATE_REJECT_ZERO_ZERO = True
PLATE_REJECT_REPEAT_LOW_SCORE = 0.62
PLATE_UNLOCK_RATIO_CONFUSION = 1.8

# Bucket to real-truck bridge (avoid late virtual ID split)
BUCKET_REAL_TRUCK_MAX_LOST = 15
BUCKET_CREATE_VIRTUAL_MIN_SCORE = 0.10

# Sliding-window voting
PLATE_WINDOW_SIZE = 24
PLATE_WINDOW_MIN_SUPPORT = 4
PLATE_WINDOW_MIN_TOTAL = 2.8
PLATE_WINDOW_STRONG_SCORE = 0.80

# Plate lock to reduce jitter and logging noise
PLATE_LOCK_MIN_SUPPORT = 8
PLATE_LOCK_MIN_TOTAL = 7.0
PLATE_UNLOCK_RATIO = 1.25

DEFAULT_PLATE_PREFIX = "UNKNOWN_"
DEFAULT_BUCKET_PREFIX = "BUCKET_"
VIRTUAL_TRUCK_MATCH_DISTANCE = 220
VIRTUAL_TRUCK_MIN_LIFE_SEC = 2.0


