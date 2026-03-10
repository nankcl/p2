# Tasks

- [x] Task 1: 创建 Qwen VL OCR 模块
  - [x] SubTask 1.1: 创建 `qwen_vl_ocr.py` 文件
  - [x] SubTask 1.2: 实现 `QwenVLOCR` 类，封装 OpenAI 兼容 API 调用
  - [x] SubTask 1.3: 实现 Base64 图像编码和消息构建
  - [x] SubTask 1.4: 实现错误处理和重试机制
  - [x] SubTask 1.5: 实现 ROI 提取和质量评估复用

- [x] Task 2: 更新配置文件
  - [x] SubTask 2.1: 在 `config.py` 中添加 OCR 引擎选择配置 `PLATE_OCR_ENGINE`
  - [x] SubTask 2.2: 添加 Qwen VL API 相关配置（API Key、Base URL、模型名称）
  - [x] SubTask 2.3: 添加 Qwen VL 特定参数配置（超时、重试次数）

- [x] Task 3: 重构车牌识别模块
  - [x] SubTask 3.1: 修改 `plate_ocr.py`，添加 OCR 引擎工厂方法
  - [x] SubTask 3.2: 统一 `recognize_candidates_from_roi` 接口
  - [x] SubTask 3.3: 确保 `is_ready()` 方法正确返回引擎状态

- [x] Task 4: 集成测试
  - [x] SubTask 4.1: 使用 `plate_8.jpg` 测试 Qwen VL 识别效果
  - [x] SubTask 4.2: 测试 API 调用失败时的降级处理
  - [x] SubTask 4.3: 验证配置切换功能

# Task Dependencies
- [Task 2] 依赖 [Task 1]（配置需要知道模块参数）
- [Task 3] 依赖 [Task 1] 和 [Task 2]
- [Task 4] 依赖 [Task 1]、[Task 2]、[Task 3]
