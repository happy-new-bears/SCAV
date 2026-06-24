import os
import subprocess

input_dir = "vgg_sound_data_later1"
output_dir = "audio_vgg_later"
audio_rate = 11625

# 创建输出文件夹
os.makedirs(output_dir, exist_ok=True)

count = 0
for file in os.listdir(input_dir):
    if file.endswith(".mp4"):
        input_path = os.path.join(input_dir, file)
        output_filename = file.replace(".mp4", ".wav")
        output_path = os.path.join(output_dir, output_filename)
        
        # 构建ffmpeg命令
        command = [
            "ffmpeg", "-y", "-i", input_path,  # -y 表示覆盖已存在的文件
            "-ar", str(audio_rate),           # 设置音频采样率为 11625Hz
            "-ac", "1",                        # 可选：将音频设置为单声道（1通道）
            output_path
        ]
        
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"提取音频: {output_path}")
        count += 1

print(f"音频提取完成，共处理 {count} 个视频。")
