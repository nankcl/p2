# 项目总结

## 1. 项目目标
本项目用于分析固定摄像头下矿卡卸矿视频，自动统计每辆车的关键事件。

核心输出：
- 车辆进场/离场时间
- 卸矿开始/结束时间与持续时长
- 每辆车的车牌号（来自 `car_number` 框 OCR）
- CSV 结构化结果与可选调试视频

## 2. 主要代码文件
业务代码主要在项目根目录（不含 `venv/`、`runs/`、`output/`）：

- `main.py`：主流程入口（检测 -> 跟踪 -> 状态机 -> 导出）
- `config.py`：集中配置参数
- `detector.py`：YOLO 检测封装（`car_number` / `bucket_tilted` / `bucket_horizontal`）
- `tracker.py`：ByteTrack 跟踪封装（跟踪 `car_number`）
- `state_manager.py`：车辆生命周期、车斗匹配、卸矿状态机、车牌投票
- `plate_ocr.py`：PaddleOCR 车牌识别与图像增强
- `utils.py`：几何计算、ROI、绘制、日志等工具函数
- `roi_tool.py`：ROI 交互式标注工具
- `extract_numbers_paddleocr_v3.py`：单图 OCR 验证脚本

## 3. 运行流程
`main.py` 主循环：
1. YOLO 检测
2. 按类别拆分为 `truck_dets`（`car_number`）与 `bucket_dets`
3. ByteTrack 更新车辆跟踪
4. 更新车辆状态（`StateManager.update_tracked_trucks`）
5. 更新车牌识别与投票（`StateManager.update_plate_numbers`）
6. 车斗匹配车辆并更新卸矿状态
7. 检查丢失/离场车辆
8. 可选输出调试画面

结束时：
- 收尾所有仍在场车辆
- 导出 `output/results.csv`
- 写入 `output/analysis.log`

## 4. 检测、跟踪与状态逻辑

### 4.1 检测类别
- `0`：`car_number`
- `1`：`bucket_tilted`
- `2`：`bucket_horizontal`

### 4.2 跟踪
- ByteTrack 仅跟踪 `car_number`。
- `state_manager` 维护长生命周期车辆对象，并处理 ID 切换容错。

### 4.3 车斗匹配
- 采用 IoU / IoMin / 中心距离混合打分。
- 仅在没有可信真实车匹配时才创建虚拟车（`ID >= 1000000`）。
- 已增强“`car_number` 短暂丢失”时的桥接逻辑，减少离场前错误拆分虚拟 ID。

### 4.4 卸矿状态机
- 连续满足“车斗倾斜”阈值 -> 开始卸矿
- 连续满足“车斗水平”阈值 -> 结束卸矿
- 离场或视频结束时自动收尾

## 5. 车牌 OCR 设计（当前版本）

`plate_ocr.py`：
- 使用 PaddleOCR（`PP-OCRv5_mobile_det` + `en_PP-OCRv5_mobile_rec`）
- ROI 质量评分（清晰度 + 对比度）
- 多阶段预处理：
  - 快速分支（放大、CLAHE、锐化）
  - 二值化分支（otsu/反色）
  - 颜色分离分支（针对黄底红字数字）
- 时序 ROI 融合（低置信场景）
- 支持 `full` / `fast` 模式切换

`state_manager.py` 车牌策略：
- 强/弱观测窗口
- 混淆字符相似度投票
- lock/unlock 抑制抖动
- 离场时 finalize 兜底
- 无效号过滤（如 `00`）

## 6. 自适应加速模式（已实现）
当一段时间未检测到车斗时：
- 自动切换到 `fast` OCR
- 增大 OCR 间隔
- 关闭重处理分支/融合（可配置）

一旦检测到车斗：
- 自动回到 `full` OCR

## 7. 输出文件
- `output/results.csv`：车辆与卸矿结果
- `output/analysis.log`：事件日志
- `output/debug_video.mp4`：可选调试视频

## 8. 关键配置分组（`config.py`）

- 检测与跟踪：
  - `CONF_THRESHOLD`, `IMGSZ`, `TRACK_THRESH`, `TRACK_BUFFER`, `MATCH_THRESH`
- 卸矿状态机：
  - `TILTED_FRAME_THRESHOLD`, `HORIZONTAL_FRAME_THRESHOLD`, `LOST_FRAME_THRESHOLD`
- 车牌 OCR 基础：
  - `PLATE_OCR_INTERVAL`, `PLATE_OCR_MIN_SCORE`, `PLATE_OCR_MIN_QUALITY`
- 车牌稳定策略：
  - `PLATE_WINDOW_*`, `PLATE_LOCK_*`, `PLATE_UNLOCK_RATIO*`
- 快慢模式切换：
  - `PLATE_FAST_WHEN_NO_BUCKET`
  - `PLATE_FAST_RECOVERY_FRAMES`
  - `PLATE_FAST_INTERVAL_SCALE`
  - `PLATE_FAST_DISABLE_EXTRA`
  - `PLATE_FAST_DISABLE_COLOR`
  - `PLATE_FAST_DISABLE_FUSION`

## 9. 非业务目录说明
以下目录通常不作为日常业务代码阅读对象：
- `venv/`, `venv_compat/`：依赖环境
- `runs/`, `runs2/`：训练/推理产物
- `output/`：运行输出

## 10. 当前实践备注
- 识别精度与速度通过 `config.py` 做权衡。
- 终端编码不一致时，少量中文注释/日志可能出现乱码，但不影响代码逻辑。
