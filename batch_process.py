"""
批量处理视频脚本
扫描指定目录下的所有视频文件，依次调用 main.py 进行处理。
"""
import os
import sys
import argparse
import subprocess
import time
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Batch process videos for mining truck analysis")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=r"D:\k\k1",
        help="Input video directory (default: D:\\k\\k1)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=r"D:\k\ko1",
        help="Output root directory (default: D:\\k\\ko1)"
    )
    parser.add_argument(
        "--skip",
        type=int,
        default=1,
        help="Frame skip interval (default: 1)"
    )
    parser.add_argument(
        "--no-debug-video",
        action="store_true",
        help="Disable debug video output"
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum frames per video (0 = all)"
    )
    parser.add_argument(
        "--video-ext",
        type=str,
        default=".mp4",
        help="Video file extension (default: .mp4)"
    )
    return parser.parse_args()


def find_videos(input_dir, ext=".mp4"):
    """查找目录下所有指定扩展名的视频文件"""
    videos = []
    input_path = Path(input_dir)
    if not input_path.exists():
        print(f"错误: 输入目录不存在: {input_dir}")
        return videos

    for f in sorted(input_path.iterdir()):
        if f.is_file() and f.suffix.lower() == ext.lower():
            videos.append(f)

    return videos


def process_video(video_path, output_dir, skip, no_debug, max_frames, script_dir):
    """处理单个视频"""
    video_name = video_path.stem
    video_output_dir = Path(output_dir) / video_name
    video_output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(Path(script_dir) / "main.py"),
        "--video", str(video_path),
        "--output", str(video_output_dir),
        "--skip", str(skip),
    ]

    if no_debug:
        cmd.append("--no-debug-video")

    if max_frames > 0:
        cmd.extend(["--max-frames", str(max_frames)])

    print(f"\n{'=' * 60}")
    print(f"处理视频: {video_path.name}")
    print(f"输出目录: {video_output_dir}")
    print(f"{'=' * 60}")

    start_time = time.time()

    try:
        result = subprocess.run(cmd, cwd=script_dir)
        elapsed = time.time() - start_time

        if result.returncode == 0:
            print(f"\n完成: {video_path.name} (耗时: {elapsed:.1f}秒)")
            return True, elapsed
        else:
            print(f"\n失败: {video_path.name} (返回码: {result.returncode})")
            return False, elapsed
    except Exception as e:
        print(f"\n错误: {video_path.name} - {e}")
        return False, 0


def main():
    args = parse_args()
    script_dir = Path(__file__).parent

    print("=" * 60)
    print("批量视频处理开始")
    print("=" * 60)
    print(f"输入目录: {args.input_dir}")
    print(f"输出目录: {args.output_dir}")
    print(f"跳帧间隔: {args.skip}")
    print(f"调试视频: {'禁用' if args.no_debug_video else '启用'}")
    if args.max_frames > 0:
        print(f"最大帧数: {args.max_frames}")

    videos = find_videos(args.input_dir, args.video_ext)

    if not videos:
        print(f"\n未找到视频文件 ({args.video_ext})")
        return

    print(f"\n找到 {len(videos)} 个视频文件:")
    for v in videos:
        print(f"  - {v.name}")

    total_start = time.time()
    results = []

    for i, video_path in enumerate(videos, 1):
        print(f"\n[{i}/{len(videos)}] ", end="")
        success, elapsed = process_video(
            video_path,
            args.output_dir,
            args.skip,
            args.no_debug_video,
            args.max_frames,
            script_dir
        )
        results.append((video_path.name, success, elapsed))

    total_elapsed = time.time() - total_start

    print("\n" + "=" * 60)
    print("批量处理完成")
    print("=" * 60)
    print(f"总耗时: {total_elapsed:.1f}秒")
    print(f"成功: {sum(1 for _, s, _ in results if s)}/{len(results)}")

    print("\n处理结果:")
    for name, success, elapsed in results:
        status = "✓ 成功" if success else "✗ 失败"
        print(f"  {status} | {name} | {elapsed:.1f}秒")


if __name__ == "__main__":
    main()
