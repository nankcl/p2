# 命令文档

以下命令默认在 `D:\p2` 目录执行。

## 1. 环境相关

### 1.1 激活虚拟环境
```powershell
.\venv\Scripts\Activate.ps1
```

### 1.2 语法检查（建议改代码后执行）
```powershell
.\venv\Scripts\python.exe -m py_compile .\main.py .\config.py .\detector.py .\tracker.py .\state_manager.py .\plate_ocr.py .\utils.py
```

## 2. 主程序运行

### 2.1 默认运行
```powershell
.\venv\Scripts\python.exe .\main.py
```

### 2.2 关闭调试视频（更快）
```powershell
.\venv\Scripts\python.exe .\main.py --no-debug-video
```

### 2.3 限制处理帧数
```powershell
.\venv\Scripts\python.exe .\main.py --max-frames 2000 --no-debug-video
```

### 2.4 跳帧加速
```powershell
.\venv\Scripts\python.exe .\main.py --skip 2 --no-debug-video
```

### 2.5 指定输出目录
```powershell
.\venv\Scripts\python.exe .\main.py --output D:\p2\output --no-debug-video
```

### 2.6 全参数示例
```powershell
.\venv\Scripts\python.exe .\main.py `
  --video D:\p2\1#溜井1#脉卸矿_20260121090102-20260121133059_1.mp4 `
  --model D:\p2\runs2\train2\weights\best.pt `
  --device cuda:0 `
  --skip 3 `
  --max-frames 6400 `
  --output D:\p2\output `
  --no-debug-video
```

## 3. ROI 标注工具

生成或更新 ROI（`roi.json`）：
```powershell
.\venv\Scripts\python.exe .\roi_tool.py
```

## 4. 单图车牌 OCR 验证

### 4.1 验证样例图（`plate_8.jpg`）
```powershell
.\venv\Scripts\python.exe .\extract_numbers_paddleocr_v3.py --image .\plate_8.jpg --expect 69
```

### 4.2 自定义图片识别
```powershell
.\venv\Scripts\python.exe .\extract_numbers_paddleocr_v3.py --image D:\path\to\image.jpg
```

## 5. 输出查看

### 5.1 查看日志尾部
```powershell
Get-Content .\output\analysis.log -Tail 120
```

### 5.2 查看 CSV 结果
```powershell
Get-Content .\output\results.csv
```

### 5.3 过滤关键日志事件
```powershell
Select-String -Path .\output\analysis.log -Pattern "Truck enter|Truck leave|Plate update|Plate finalize|Analysis completed"
```

## 6. 调参方向（`config.py`）

- 速度优先：
  - `PLATE_FAST_WHEN_NO_BUCKET`
  - `PLATE_FAST_RECOVERY_FRAMES`
  - `PLATE_FAST_INTERVAL_SCALE`
  - `PLATE_OCR_INTERVAL`, `PLATE_OCR_INTERVAL_LOCKED`

- 精度优先：
  - `PLATE_OCR_MIN_SCORE`, `PLATE_OCR_WEAK_MIN_SCORE`
  - `PLATE_OCR_USE_COLOR_VARIANTS`
  - `PLATE_OCR_USE_TEMPORAL_FUSION`
  - `PLATE_FUSION_*`

修改配置/代码后建议先执行语法检查，再跑主程序。

## 7. 常用预设

### 7.1 快速冒烟测试
```powershell
.\venv\Scripts\python.exe .\main.py --max-frames 1200 --skip 2 --no-debug-video
```

### 7.2 指定片段回归（识别验证）
```powershell
.\venv\Scripts\python.exe .\main.py --max-frames 7600 --skip 3 --no-debug-video
```

### 7.3 长时运行（关闭调试视频）
```powershell
.\venv\Scripts\python.exe .\main.py --max-frames 20000 --skip 2 --no-debug-video
```
