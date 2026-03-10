# Checklist

## 功能实现
- [x] `qwen_vl_ocr.py` 文件已创建
- [x] `QwenVLOCR` 类实现了 `is_ready()` 方法
- [x] `QwenVLOCR` 类实现了 `recognize_candidates_from_roi()` 方法
- [x] `QwenVLOCR` 类实现了 `extract_roi_with_quality()` 方法
- [x] API 调用使用 `OPENAI_API_KEY` 环境变量

## 配置更新
- [x] `config.py` 添加了 `PLATE_OCR_ENGINE` 配置项
- [x] `config.py` 添加了 `QWEN_VL_BASE_URL` 配置项
- [x] `config.py` 添加了 `QWEN_VL_MODEL` 配置项
- [x] `config.py` 添加了 `QWEN_VL_TIMEOUT` 配置项

## 模块集成
- [x] `plate_ocr.py` 支持根据配置选择 OCR 引擎
- [x] Qwen VL 和 PaddleOCR 接口统一
- [x] 错误处理不会中断主流程

## 测试验证
- [x] 使用 `plate_8.jpg` 测试识别结果正确（识别为 69）
- [x] 配置切换到 PaddleOCR 时功能正常
- [x] API 调用失败时有适当的错误处理（降级到 PaddleOCR）
