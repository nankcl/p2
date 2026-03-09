"""
ROI 交互标注工具
独立运行此脚本，在视频第一帧上标注 ROI 多边形区域。

操作:
  - 左键点击: 添加 ROI 顶点
  - 右键点击: 撤销上一个顶点
  - 按 'c' 键: 闭合多边形并预览
  - 按 'r' 键: 重置所有点
  - 按回车或 'q' 键: 确认保存并退出
  - 按 ESC 键: 不保存退出
"""
import os
import sys
import json
import cv2
import numpy as np
from datetime import datetime

import config


class ROIDrawer:
    def __init__(self, frame, scale=1.0):
        self.original_frame = frame
        self.scale = scale
        if scale != 1.0:
            h, w = frame.shape[:2]
            new_w = int(w * scale)
            new_h = int(h * scale)
            self.display_frame = cv2.resize(frame, (new_w, new_h))
        else:
            self.display_frame = frame.copy()
        self.points = []
        self.closed = False
        self.window_name = "ROI Tool - Left:Add | Right:Undo | C:Close | R:Reset | Enter:Save"

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if not self.closed:
                self.points.append((x, y))
                self._redraw()
        elif event == cv2.EVENT_RBUTTONDOWN:
            if not self.closed and self.points:
                self.points.pop()
                self._redraw()

    def _redraw(self):
        vis = self.display_frame.copy()

        if len(self.points) > 0:
            # 绘制已有的点和线
            pts = np.array(self.points, dtype=np.int32)
            for i, pt in enumerate(self.points):
                cv2.circle(vis, pt, 5, (0, 0, 255), -1)
                cv2.putText(vis, str(i + 1), (pt[0] + 8, pt[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

            if len(self.points) > 1:
                cv2.polylines(vis, [pts], isClosed=self.closed,
                              color=(0, 255, 255), thickness=2)

            if self.closed and len(self.points) >= 3:
                overlay = vis.copy()
                cv2.fillPoly(overlay, [pts], (0, 180, 0))
                cv2.addWeighted(overlay, 0.3, vis, 0.7, 0, vis)

        # 绘制操作提示
        help_text = f"Points: {len(self.points)} | "
        if self.closed:
            help_text += "CLOSED - Press Enter to save, R to reset"
        else:
            help_text += "Click to add points, C to close"
        cv2.rectangle(vis, (0, 0), (700, 30), (0, 0, 0), -1)
        cv2.putText(vis, help_text, (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow(self.window_name, vis)

    def run(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        self._redraw()

        while True:
            key = cv2.waitKey(1) & 0xFF

            if key == ord('c'):
                if len(self.points) >= 3:
                    self.closed = True
                    self._redraw()
                else:
                    print("至少需要 3 个点才能闭合多边形")

            elif key == ord('r'):
                self.points = []
                self.closed = False
                self._redraw()

            elif key == 13 or key == ord('q'):  # Enter or q
                if len(self.points) >= 3:
                    cv2.destroyAllWindows()
                    return self._get_original_points()
                else:
                    print("至少需要 3 个点才能保存")

            elif key == 27:  # ESC
                cv2.destroyAllWindows()
                return None

        cv2.destroyAllWindows()
        return None

    def _get_original_points(self):
        """将显示坐标转换回原始分辨率坐标"""
        if self.scale == 1.0:
            return self.points
        return [(int(x / self.scale), int(y / self.scale)) for x, y in self.points]


def main():
    video_path = config.VIDEO_PATH
    output_path = config.ROI_JSON_PATH

    if not os.path.exists(video_path):
        print(f"视频文件不存在: {video_path}")
        sys.exit(1)

    # 读取第一帧
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("无法读取视频第一帧")
        sys.exit(1)

    h, w = frame.shape[:2]
    print(f"视频分辨率: {w}x{h}")

    # 计算缩放比使窗口适合屏幕（假设屏幕约 1920x1080）
    scale = min(1600 / w, 900 / h, 1.0)
    print(f"显示缩放比: {scale:.2f}")

    drawer = ROIDrawer(frame, scale)
    points = drawer.run()

    if points is None:
        print("未保存 ROI，已退出")
        sys.exit(0)

    # 保存 ROI
    roi_data = {
        "roi_points": points,
        "video_width": w,
        "video_height": h,
        "created_at": datetime.now().isoformat(),
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(roi_data, f, indent=2, ensure_ascii=False)

    print(f"ROI 已保存到: {output_path}")
    print(f"顶点数量: {len(points)}")
    print(f"坐标: {points}")


if __name__ == "__main__":
    main()
