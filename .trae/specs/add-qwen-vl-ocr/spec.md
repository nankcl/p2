# Qwen3-VL-Plus 车牌识别集成 Spec

## Why
当前项目使用 PaddleOCR 进行车牌识别，存在以下问题：
1. 对黄底红字数字识别效果不稳定
2. 需要复杂的图像预处理和多分支策略
3. 时序融合和投票机制增加了系统复杂度

使用 Qwen3-VL-Plus 视觉语言模型可以：
1. 利用强大的视觉理解能力直接识别车牌
2. 简化图像预处理流程
3. 提高识别准确率

## What Changes
- 新增 `qwen_vl_ocr.py` 模块，封装 Qwen3-VL-Plus API 调用
- 修改 `plate_ocr.py`，添加 Qwen VL 作为可选识别引擎
- 修改 `config.py`，添加 Qwen VL 相关配置项
- 修改 `state_manager.py`，适配新的 OCR 接口

## Impact
- Affected specs: 车牌识别模块
- Affected code: `plate_ocr.py`, `config.py`, `state_manager.py`

## ADDED Requirements

### Requirement: Qwen3-VL-Plus 车牌识别引擎

系统应提供基于 Qwen3-VL-Plus 的车牌识别能力，作为 PaddleOCR 的替代方案。

#### Scenario: 成功识别车牌
- **WHEN** 系统从视频帧中提取车牌区域 ROI
- **AND** 调用 Qwen3-VL-Plus API 进行识别
- **THEN** 返回识别到的数字字符串和置信度

#### Scenario: API 调用失败
- **WHEN** Qwen3-VL-Plus API 调用失败（网络错误、配额限制等）
- **THEN** 记录错误日志并返回空结果，不中断主流程

#### Scenario: 环境变量配置
- **WHEN** 系统启动时检测 `OPENAI_API_KEY` 环境变量
- **THEN** 使用该密钥初始化 Qwen VL 客户端

### Requirement: OCR 引擎切换配置

系统应支持通过配置切换 OCR 引擎。

#### Scenario: 配置使用 Qwen VL
- **WHEN** `config.PLATE_OCR_ENGINE = "qwen_vl"`
- **THEN** 使用 Qwen3-VL-Plus 进行车牌识别

#### Scenario: 配置使用 PaddleOCR
- **WHEN** `config.PLATE_OCR_ENGINE = "paddle"` 或未配置
- **THEN** 使用 PaddleOCR 进行车牌识别（默认行为）

## MODIFIED Requirements

### Requirement: 车牌识别模块接口

车牌识别模块应提供统一的接口，支持多种 OCR 引擎。

**修改内容**：
- `PaddlePlateOCR` 类重构为 `PlateOCRManager`，统一管理多种 OCR 引擎
- 新增 `QwenVLOCR` 类，封装 Qwen3-VL-Plus API
- 保留原有 PaddleOCR 功能作为备选方案

## REMOVED Requirements

无移除的需求。保留 PaddleOCR 作为备选方案。
