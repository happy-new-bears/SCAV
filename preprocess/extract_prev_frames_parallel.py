import os
import subprocess
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

# 配置路径
input_dir = "/bask/homes/h/hxh347/jiaoj-rep-learn/huhan/data-download-GPU-version/vgg_sound_data_later1"
prev_frame_dir = "/bask/homes/h/hxh347/jiaoj-rep-learn/huhan/data-download-GPU-version/prev_frames_later"
error_log_file = "prev_frame_errors.txt"

os.makedirs(prev_frame_dir, exist_ok=True)
video_files = [f for f in os.listdir(input_dir) if f.endswith(".mp4")]

def process_video(file):
    video_path = os.path.join(input_dir, file)
    video_id = file[:-4]
    output_name = f"{video_id}.jpg"
    prev_frame_path = os.path.join(prev_frame_dir, output_name)

    try:
        # 获取视频时长
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", video_path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        duration = float(result.stdout.strip())
        midpoint = duration / 2

        # 获取帧率
        result_fps = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate",
             "-of", "default=noprint_wrappers=1:nokey=1", video_path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        fps_str = result_fps.stdout.strip()
        if '/' in fps_str:
            num, denom = map(int, fps_str.split('/'))
            fps = num / denom
        else:
            fps = float(fps_str)

        prev_time = midpoint - (1 / fps)
        if prev_time < 0:
            return f"[跳过] 视频太短: {file}"

        # 提取前一帧
        subprocess.run(
            ["ffmpeg", "-y", "-i", video_path, "-ss", str(prev_time),
             "-vframes", "1", prev_frame_path],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        return None  # 成功则返回 None

    except Exception as e:
        return f"[错误] {file}: {e}"

if __name__ == "__main__":
    print(f"🚀 使用 {cpu_count()} 核心开始并行提取帧...")
    with Pool(processes=cpu_count()) as pool:
        results = list(tqdm(pool.imap(process_video, video_files), total=len(video_files)))

    errors = [r for r in results if r]
    if errors:
        with open(error_log_file, "w") as f:
            for err in errors:
                f.write(err + "\n")
        print(f"❗ 失败视频数量: {len(errors)}，已保存至 {error_log_file}")

    print(f"✅ 所有视频处理完毕，成功数: {len(video_files) - len(errors)} / {len(video_files)}")
