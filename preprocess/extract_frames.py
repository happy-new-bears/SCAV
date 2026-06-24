#/bask/homes/h/hxh347/jiaoj-rep-learn/huhan/data-download-GPU-version
import os
import subprocess

# 设置输入和输出文件夹
input_dir = "vgg_sound_data_later1"
output_dir = "frames_vgg_later"
os.makedirs(output_dir, exist_ok=True)

count = 0
for file in os.listdir(input_dir):
    if file.endswith(".mp4"):
        video_path = os.path.join(input_dir, file)
        output_path = os.path.join(output_dir, file[:-4] + ".jpg")  # 去掉.mp4后缀
        
        # 获取视频时长（秒）
        try:
            # 使用ffprobe获取时长
            result = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    video_path
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            duration = float(result.stdout.strip())
            midpoint = duration / 2

            # 提取中间帧
            ffmpeg_command = [
                "ffmpeg", "-y", "-i", video_path,
                "-ss", str(midpoint),
                "-vframes", "1",
                output_path
            ]
            subprocess.run(ffmpeg_command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"提取帧: {output_path}")
            count += 1
        except Exception as e:
            print(f"出错: {file}, 错误: {e}")

print(f"完成，共提取 {count} 个视频的中间帧。")
