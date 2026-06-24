import os
import cv2
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
import threading

# 配置路径
frame_dir = "frames_vgg_later"
prev_frame_dir = "prev_frames_later"
flow_x_dir = "flow_vgg_later/flow_x"
flow_y_dir = "flow_vgg_later/flow_y"
resize_hw = (224, 224)
error_log_file = "optic_flow_errors.txt"

# 创建输出目录
os.makedirs(flow_x_dir, exist_ok=True)
os.makedirs(flow_y_dir, exist_ok=True)

# 获取所有图像文件
all_images = [f for f in os.listdir(frame_dir) if f.endswith(".jpg")]
errors = []
lock = threading.Lock()  # 用于线程安全地写入错误列表

def process_image(img_name):
    img2_path = os.path.join(frame_dir, img_name)
    img1_path = os.path.join(prev_frame_dir, img_name)

    if not os.path.exists(img1_path) or not os.path.exists(img2_path):
        with lock:
            errors.append(f"[跳过] 缺失帧: {img_name}")
        return

    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    if img1 is None or img2 is None:
        with lock:
            errors.append(f"[跳过] 图像读取失败: {img_name}")
        return

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    if not hasattr(cv2, "optflow") or not hasattr(cv2.optflow, "DualTVL1OpticalFlow_create"):
        raise RuntimeError("⚠️ OpenCV 安装缺失 optflow 模块，请使用包含 `opencv-contrib-python` 的版本。")

    tvl1 = cv2.optflow.DualTVL1OpticalFlow_create()
    flow = tvl1.calc(gray1, gray2, None)
    flow_x = flow[..., 0]
    flow_y = flow[..., 1]

    flow_x_img = cv2.normalize(flow_x, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    flow_y_img = cv2.normalize(flow_y, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    flow_x_img = cv2.resize(flow_x_img, resize_hw, interpolation=cv2.INTER_LINEAR)
    flow_y_img = cv2.resize(flow_y_img, resize_hw, interpolation=cv2.INTER_LINEAR)

    cv2.imwrite(os.path.join(flow_x_dir, img_name), flow_x_img)
    cv2.imwrite(os.path.join(flow_y_dir, img_name), flow_y_img)

# 多线程并行处理
print("🚀 启动多线程光流计算...")
with ThreadPoolExecutor(max_workers=8) as executor:
    list(tqdm(executor.map(process_image, all_images), total=len(all_images)))

# 写入错误日志
if errors:
    with open(error_log_file, "w") as f:
        for err in errors:
            f.write(err + "\n")
    print(f"\n❗ 有 {len(errors)} 个错误，已保存至 {error_log_file}")
else:
    print("\n✅ 所有图像光流计算成功！")
