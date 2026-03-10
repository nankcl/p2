# 批量处理 D:\k\k1 目录下视频的计划

## 目标
批量处理 `D:\k\k1` 目录下的所有视频文件，每个视频的输出结果放在 `D:\k` 目录下，以视频名命名子目录。

## 目录结构示例
```
D:\k\
├── k1\
│   ├── 1.mp4
│   ├── 2.mp4
│   └── ...
├── 1\
│   ├── results.csv
│   └── analysis.log
├── 2\
│   ├── results.csv
│   └── analysis.log
└── ...
```

## 实现方案

创建一个批处理脚本 `batch_process.py`，功能如下：

### 步骤 1：创建批处理脚本
在 `d:\p2` 目录下创建 `batch_process.py`，包含：
- 扫描指定目录下的所有 `.mp4` 文件
- 为每个视频创建对应的输出目录
- 调用 `main.py` 处理每个视频
- 记录处理进度和结果

### 步骤 2：脚本参数
- `--input-dir`: 输入视频目录（默认 `D:\k\k1`）
- `--output-dir`: 输出根目录（默认 `D:\k`）
- `--skip`: 跳帧间隔
- `--no-debug-video`: 禁用调试视频输出

### 步骤 3：运行命令示例
```powershell
.\venv\Scripts\python.exe .\batch_process.py --input-dir D:\k\k1 --output-dir D:\k --no-debug-video
```

## 输出结果
每个视频处理完成后，在输出目录下生成：
- `results.csv`: 车辆识别和卸矿记录
- `analysis.log`: 处理日志
- `debug_video.mp4`: 调试视频（可选）
