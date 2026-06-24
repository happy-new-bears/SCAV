## 检查无误的代码
import os
import csv
import numpy as np
from PIL import Image
from scipy.io import wavfile
from scipy import signal
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.transforms.functional as TF
import random
import json

import matplotlib.pyplot as plt
import torchvision.transforms.functional as TF
import os

# --- Main execution block ---
import random

def denormalize_tensor(tensor, mean, std):
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    return tensor * std + mean

def visualize_and_save(frame, gt_map, file_id, save_dir="visualizations", alpha=0.5):
    """
    可视化图像和 GT Map 的叠加热力图效果，并保存。
    """
    import matplotlib.pyplot as plt
    import torchvision.transforms.functional as TF
    import numpy as np
    import os

    os.makedirs(save_dir, exist_ok=True)

    # 反归一化图像
    frame_tensor = frame.squeeze(0).cpu()  # [3, 224, 448]
    frame_tensor = denormalize_tensor(frame_tensor,
                                      mean=[0.48145466, 0.4578275, 0.40821073],
                                      std=[0.26862954, 0.26130258, 0.27577711])
    frame_tensor = torch.clamp(frame_tensor, 0, 1)
    frame_np = frame_tensor.permute(1, 2, 0).numpy()  # [H, W, C] for imshow

    # 处理 GT Map
    gt_map_np = gt_map.squeeze(0).cpu().numpy()  # [224, 448]

    # 可视化
    plt.figure(figsize=(6, 4))
    plt.imshow(frame_np)
    plt.imshow(gt_map_np, cmap='jet', alpha=alpha)  # 热力图叠加
    plt.title(f"Overlay: {file_id}")
    plt.axis('off')

    save_path = os.path.join(save_dir, f"{file_id}_overlay.png")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"✅ 保存叠加图像: {save_path}")



# --- 数据加载辅助函数 ---
def load_image(path):
    """加载并转换图像为RGB格式。"""
    return Image.open(path).convert('RGB')

def load_flow(path):
    """加载并转换光流图像为灰度图。"""
    return Image.open(path).convert('L')

def load_audio(path, mode, duration=3.0, samplerate=22050):
    """加载音频文件并计算其声谱图。"""
    sr, samples = wavfile.read(path)
    if mode == 'test':
        # 在测试模式下，从音频中心截取
        mid_point = len(samples) / 2
        start_sample = int(mid_point - (duration / 2 * sr))
        end_sample = int(mid_point + (duration / 2 * sr))
        audio = samples[max(0, start_sample):min(len(samples), end_sample)]
    else:
        # 训练模式可以加载完整音频或随机截取，这里与您的参考保持一致
        audio = samples

    # 标准化音频
    audio = audio / 32767.0

    # 如果音频太短，则重复它
    if len(audio) < samplerate * duration:
        n = int(samplerate * duration / len(audio)) + 1
        audio = np.tile(audio, n)
        
    # 裁剪到期望的长度
    audio = audio[:int(samplerate * duration)]

    # 计算声谱图
    frequencies, times, spectrogram = signal.spectrogram(audio, samplerate, nperseg=512, noverlap=274)
    spectrogram = np.log(spectrogram + 1e-7) # 使用log以增加稳定性
    return spectrogram.astype(np.float32)

def load_all_bboxes_from_vggss_json(json_path):
    """
    从 vggss.json 文件加载所有视频的原始边界框信息。
    """
    gt_bboxes_raw = {}
    with open(json_path, 'r') as f:
        annotations = json.load(f)
    for anno in annotations:
        # vggss.json 中的 'file' 字段是 'videoID_frameNum' 形式
        gt_bboxes_raw[anno['file']] = anno['bbox']
    return gt_bboxes_raw

def bbox2gtmap(bboxes_pair, img_width=224, img_height=224):
    """
    将一对边界框列表转换为热力图（Ground Truth Map）。
    bboxes_pair: [bboxes_src1, bboxes_src2]，其中每个 bboxes_srcN 是一个列表，包含多个 [xmin, ymin, xmax, ymax] 边界框。
    """
    gt_map = np.zeros([img_height, img_width * 2], dtype=np.float32) # 初始化为两倍宽度
    
    # 第一个图像的 bbox (在左侧 0-223 像素宽度)
    for xmin, ymin, xmax, ymax in bboxes_pair[0]:
        # 确保坐标在有效范围内并转换为整数
        xmin, ymin, xmax, ymax = int(xmin), int(ymin), int(xmax), int(ymax)
        temp_mask = np.zeros([img_height, img_width], dtype=np.float32)
        temp_mask[ymin:ymax, xmin:xmax] = 1
        gt_map[:, :img_width] += temp_mask
    
    # 第二个图像的 bbox (在右侧 224-447 像素宽度)
    for xmin, ymin, xmax, ymax in bboxes_pair[1]:
        # 确保坐标在有效范围内并转换为整数
        xmin, ymin, xmax, ymax = int(xmin), int(ymin), int(xmax), int(ymax)
        temp_mask = np.zeros([img_height, img_width], dtype=np.float32)
        temp_mask[ymin:ymax, xmin:xmax] = 1
        gt_map[:, img_width:] += temp_mask

    # 规范化，确保像素值在 0 或 1，如果多个 bbox 重叠，则仍为 1
    gt_map[gt_map > 0] = 1
    return gt_map

# --- 自定义 Dataset 类 ---
class VGGSoundDuetDataset(Dataset):
    def __init__(self, mode, img_files, audio_files, img_path, flow_path, audio_path, concat_num, audio_transform=None, all_raw_bboxes=None):
        super().__init__()
        self.mode = mode
        self.audio_path = audio_path
        self.img_path = img_path
        self.flow_path = flow_path
        self.concat_num = concat_num
        self.audio_files = audio_files # For train: list of single filenames. For test: list of [[file1, file2], ...]
        self.img_files = img_files     # For train: list of single filenames. For test: list of [[file1, file2], ...]
        self.audio_transform = audio_transform
        self.all_raw_bboxes = all_raw_bboxes # From vggss.json: {file_id: [bbox1, ...]}

        # 图像和光流归一化
        self.img_normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                 std=[0.26862954, 0.26130258, 0.27577711])
        ])
        self.flow_normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]) # 光流通常在[0, 255]之间，标准化到[-1, 1]
        ])

        # 图像大小调整
        if self.mode == 'train':
            self.img_resize = transforms.Compose([transforms.Resize(int(224 * 1.1), Image.BICUBIC)])
        else:
            self.img_resize = transforms.Compose([transforms.Resize((224, 224), Image.BICUBIC)])

    def __getitem__(self, idx):
        if self.mode == 'train':
            primary_file_id_with_frame = self.img_files[idx]
            primary_base_id = primary_file_id_with_frame.split('.')[0]

            # Collect items for potential summing later
            frames_for_processing = []
            flows_x_for_processing = []
            flows_y_for_processing = []
            spectrograms_to_sum = [] # Will store individual spectrograms before summing

            # Load primary item
            imgpath1 = os.path.join(self.img_path, primary_file_id_with_frame)
            flow_xpath1 = os.path.join(self.flow_path, "flow_x", primary_file_id_with_frame)
            flow_ypath1 = os.path.join(self.flow_path, "flow_y", primary_file_id_with_frame)
            audiopath1 = os.path.join(self.audio_path, self.audio_files[idx])
            
            frame1 = load_image(imgpath1)
            flow_x1 = load_flow(flow_xpath1)
            flow_y1 = load_flow(flow_ypath1)
            spectrogram1 = load_audio(audiopath1, self.mode)
            
            # Apply common transforms and append to lists
            frames_for_processing.append(self.img_resize(frame1))
            flows_x_for_processing.append(self.img_resize(flow_x1))
            flows_y_for_processing.append(self.img_resize(flow_y1))
            spectrograms_to_sum.append(self.audio_transform(spectrogram1))

            # Load secondary item (randomly selected)
            all_possible_mix_indices = list(range(len(self.img_files)))
            mix_idx = random.choice([i for i in all_possible_mix_indices if i != idx])
            
            secondary_file_id_with_frame = self.img_files[mix_idx]
            secondary_base_id = secondary_file_id_with_frame.split('.')[0]

            imgpath2 = os.path.join(self.img_path, secondary_file_id_with_frame)
            flow_xpath2 = os.path.join(self.flow_path, "flow_x", secondary_file_id_with_frame)
            flow_ypath2 = os.path.join(self.flow_path, "flow_y", secondary_file_id_with_frame)
            audiopath2 = os.path.join(self.audio_path, self.audio_files[mix_idx])

            frame2 = load_image(imgpath2)
            flow_x2 = load_flow(flow_xpath2)
            flow_y2 = load_flow(flow_ypath2)
            spectrogram2 = load_audio(audiopath2, self.mode)

            frames_for_processing.append(self.img_resize(frame2))
            flows_x_for_processing.append(self.img_resize(flow_x2))
            flows_y_for_processing.append(self.img_resize(flow_y2))
            spectrograms_to_sum.append(self.audio_transform(spectrogram2))

            # Apply same random crop and horizontal flip to both images and their flows
            # This requires applying transforms to PIL Images before ToTensor
            i, j, h, w = transforms.RandomCrop.get_params(frames_for_processing[0], output_size=(224, 224))
            do_flip = random.random() > 0.5

            processed_frames = []
            processed_flows_x = []
            processed_flows_y = []

            for k in range(self.concat_num):
                frame_k = frames_for_processing[k]
                flow_x_k = flows_x_for_processing[k]
                flow_y_k = flows_y_for_processing[k]

                # Crop
                frame_k = TF.crop(frame_k, i, j, h, w)
                flow_x_k = TF.crop(flow_x_k, i, j, h, w)
                flow_y_k = TF.crop(flow_y_k, i, j, h, w)

                # Flip
                if do_flip:
                    frame_k = TF.hflip(frame_k)
                    flow_x_k = TF.hflip(flow_x_k)
                    flow_y_k = TF.hflip(flow_y_k)

                # Normalize and ToTensor
                processed_frames.append(self.img_normalize(frame_k))
                processed_flows_x.append(self.flow_normalize(flow_x_k))
                processed_flows_y.append(self.flow_normalize(flow_y_k))

            # Concatenate images and flows horizontally (along last dimension for PIL Images, then ToTensor)
            # After ToTensor, we concatenate along the width dimension (dim=3 for batch, C, H, W).
            # Here, we need to concatenate the tensors after normalization.
            frame = torch.cat(processed_frames, dim=2) # Concatenate along width for images: [C, H, W1+W2]
            
            # Flow x and flow y are single channel, so we concatenate them individually along width
            flow_x = torch.cat(processed_flows_x, dim=2) # [1, H, W1+W2]
            flow_y = torch.cat(processed_flows_y, dim=2) # [1, H, W1+W2]
            
            # Then stack flow_x and flow_y to form a 2-channel flow tensor
            flow = torch.cat((flow_x, flow_y), dim=0) # [2, H, W1+W2]

            # Sum and average spectrograms
            spectrogram = sum(spectrograms_to_sum) / self.concat_num 
            if spectrogram.dim() == 2:
                spectrogram = spectrogram.unsqueeze(0) # Becomes [1, Freq, Time]


            file_ids = f"{primary_base_id}+{secondary_base_id}"
            
            # Training set doesn't need GT bbox, return a placeholder
            gt_map = torch.zeros((224, 224 * self.concat_num), dtype=torch.float32) 

            return frame, flow, spectrogram, file_ids, gt_map

        elif self.mode == 'test':
            # Collect items for potential summing later (for consistency with train mode, though concat_num=2 here too)
            frames_for_processing = []
            flows_x_for_processing = []
            flows_y_for_processing = []
            spectrograms_to_sum = []

            # Load primary item
            img_file1 = self.img_files[idx][0]
            audio_file1 = self.audio_files[idx][0]
            base_id1 = img_file1.split('.')[0]

            imgpath1 = os.path.join(self.img_path, img_file1)
            flow_xpath1 = os.path.join(self.flow_path, "flow_x", img_file1)
            flow_ypath1 = os.path.join(self.flow_path, "flow_y", img_file1)
            audiopath1 = os.path.join(self.audio_path, audio_file1)
            
            frame1 = load_image(imgpath1)
            flow_x1 = load_flow(flow_xpath1)
            flow_y1 = load_flow(flow_ypath1)
            spectrogram1 = load_audio(audiopath1, self.mode)

            frames_for_processing.append(self.img_resize(frame1))
            flows_x_for_processing.append(self.img_resize(flow_x1))
            flows_y_for_processing.append(self.img_resize(flow_y1))
            spectrograms_to_sum.append(self.audio_transform(spectrogram1))

            # Load secondary item
            img_file2 = self.img_files[idx][1]
            audio_file2 = self.audio_files[idx][1]
            base_id2 = img_file2.split('.')[0]

            imgpath2 = os.path.join(self.img_path, img_file2)
            flow_xpath2 = os.path.join(self.flow_path, "flow_x", img_file2)
            flow_ypath2 = os.path.join(self.flow_path, "flow_y", img_file2)
            audiopath2 = os.path.join(self.audio_path, audio_file2)

            frame2 = load_image(imgpath2)
            flow_x2 = load_flow(flow_xpath2)
            flow_y2 = load_flow(flow_ypath2)
            spectrogram2 = load_audio(audiopath2, self.mode)

            frames_for_processing.append(self.img_resize(frame2))
            flows_x_for_processing.append(self.img_resize(flow_x2))
            flows_y_for_processing.append(self.img_resize(flow_y2))
            spectrograms_to_sum.append(self.audio_transform(spectrogram2))

            # Process images and flows (only resize for test mode, no random crop/flip)
            processed_frames = []
            processed_flows_x = []
            processed_flows_y = []
            for k in range(self.concat_num):
                frame_k = frames_for_processing[k]
                flow_x_k = flows_x_for_processing[k]
                flow_y_k = flows_y_for_processing[k]

                processed_frames.append(self.img_normalize(frame_k))
                processed_flows_x.append(self.flow_normalize(flow_x_k))
                processed_flows_y.append(self.flow_normalize(flow_y_k))

            # Concatenate images and flows horizontally
            frame = torch.cat(processed_frames, dim=2) # Concatenate along width for images: [C, H, W1+W2]
            flow_x = torch.cat(processed_flows_x, dim=2) # [1, H, W1+W2]
            flow_y = torch.cat(processed_flows_y, dim=2) # [1, H, W1+W2]
            flow = torch.cat((flow_x, flow_y), dim=0) # [2, H, W1+W2]

            # Sum and average spectrograms
            spectrogram = sum(spectrograms_to_sum) / self.concat_num
            if spectrogram.dim() == 2:
                spectrogram = spectrogram.unsqueeze(0) # Ensure [1, Freq, Time]

            file_ids = f"{base_id1}+{base_id2}"

            bboxes_src1_raw = self.all_raw_bboxes.get(base_id1, [])
            bboxes_src2_raw = self.all_raw_bboxes.get(base_id2, [])

            bboxes_src1_scaled = [(np.clip(np.array(bbox), 0, 1) * 224).astype(int).tolist() for bbox in bboxes_src1_raw]
            bboxes_src2_scaled = [(np.clip(np.array(bbox), 0, 1) * 224).astype(int).tolist() for bbox in bboxes_src2_raw]

            gt_map = bbox2gtmap([bboxes_src1_scaled, bboxes_src2_scaled])
            gt_map = torch.from_numpy(gt_map).float()

            return frame, flow, spectrogram, file_ids, gt_map

    def __len__(self):
        return len(self.img_files)

# --- Audio Transform ---
audio_transform = transforms.Compose([
    transforms.ToTensor(), 
    transforms.Normalize(mean=[0.0], std=[12.0]) 
])

# --- Configuration class ---
class Args:
    """用于存放所有配置参数的类。"""
    train_data_path = '/bask/projects/j/jiaoj-rep-learn/huhan/data-download-GPU-version/vggss/'
    test_data_path = '/bask/projects/j/jiaoj-rep-learn/huhan/data-download-GPU-version/vggss/'
    trainset = 'vggsound_duet'
    testset = 'vggsound_duet'
    batch_size = 4
    num_workers = 0
    concat_num = 2
    test_gt_path = './metadata/vggss.json'

# Instantiate Args
args = Args()

# --- get_train_dataloader function ---
def get_train_dataloader(args):
    print("\n--- 准备训练数据加载器 ---")
    audio_path = os.path.join(args.train_data_path, "audio/")
    img_path = os.path.join(args.train_data_path, "frames/")
    flow_path = os.path.join(args.train_data_path, "flow/")

    metadata_path = f"metadata/{args.trainset}_train.txt"
    print(f"从元数据文件加载: {metadata_path}")
    
    dataset_base_ids = []
    with open(metadata_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 1:
                dataset_base_ids.append(parts[0]) 
    
    print(f"原始文件数量 (base IDs from metadata): {len(dataset_base_ids)}")

    actual_img_files_full = {f for f in os.listdir(img_path) if f.endswith('.jpg')}
    actual_audio_files_full = {f for f in os.listdir(audio_path) if f.endswith('.wav')}

    filtered_train_frame_files = []
    filtered_train_audio_files = [] 

    print("\n--- 开始过滤文件以确保图像和音频都存在 ---")
    image_missing_count = 0
    audio_missing_count = 0
    total_checked = 0

    for base_id_with_frame in dataset_base_ids:
        total_checked += 1
        full_frame_file_name = f"{base_id_with_frame}.jpg"
        audio_file_name_train = f"{base_id_with_frame}.wav" 

        if full_frame_file_name not in actual_img_files_full:
            image_missing_count += 1
            continue 

        if audio_file_name_train not in actual_audio_files_full:
            audio_missing_count += 1
            continue 
        
        filtered_train_frame_files.append(full_frame_file_name)
        filtered_train_audio_files.append(audio_file_name_train) 
    
    filtered_train_frame_files = sorted(filtered_train_frame_files)
    filtered_train_audio_files = sorted(filtered_train_audio_files)

    print(f"在 {metadata_path} 中找到的条目总数: {len(dataset_base_ids)}")
    print(f"缺少图像文件的条目: {image_missing_count}")
    print(f"缺少音频文件的条目 (在图像文件存在的前提下): {audio_missing_count}")
    print(f"过滤后训练集图像文件数量: {len(filtered_train_frame_files)}")
    print("--- 文件过滤完成 ---")
    print()

    music_duet_dataset_train = VGGSoundDuetDataset(
        mode='train',
        img_files=filtered_train_frame_files,
        audio_files=filtered_train_audio_files,
        img_path=img_path,
        flow_path=flow_path,
        audio_path=audio_path,
        concat_num=args.concat_num,
        audio_transform=audio_transform,
        all_raw_bboxes=None
    )

    train_loader = DataLoader(
        dataset=music_duet_dataset_train,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers
    )
    print("训练数据加载器准备完成。")
    return train_loader

# --- get_test_dataloader function ---
def get_test_dataloader(args):
    print("\n--- 准备测试数据加载器 ---")
    audio_path = os.path.join(args.test_data_path, "audio/")
    img_path = os.path.join(args.test_data_path, "frames/")
    flow_path = os.path.join(args.test_data_path, "flow/")

    test_csv_path = f'metadata/{args.testset}_test.csv'
    print(f"从元数据文件加载: {test_csv_path}")

    paired_data_base_ids = []
    with open(test_csv_path, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 4:
                id1 = row[0].strip().replace('|', '').strip()
                id2 = row[2].strip().replace('|', '').strip()
                if id1 and id2:
                    paired_data_base_ids.append((id1, id2))
            
    print(f"原始配对文件数量 (base IDs): {len(paired_data_base_ids)}")

    final_img_pairs = []
    final_audio_pairs = []

    actual_audio_files_full = {f for f in os.listdir(audio_path) if f.endswith('.wav')}
    actual_img_files_full = {f for f in os.listdir(img_path) if f.endswith('.jpg')}

    print("\n--- 开始过滤测试集文件以确保图像和音频都存在 ---")
    pair_missing_count = 0
    for id1_full, id2_full in paired_data_base_ids:
        img1_file_name = f"{id1_full}.jpg"
        audio1_file_name = f"{id1_full}.wav" 
        
        img2_file_name = f"{id2_full}.jpg"
        audio2_file_name = f"{id2_full}.wav"

        img1_exists = img1_file_name in actual_img_files_full
        audio1_exists = audio1_file_name in actual_audio_files_full
        
        img2_exists = img2_file_name in actual_img_files_full
        audio2_exists = audio2_file_name in actual_audio_files_full

        if img1_exists and audio1_exists and img2_exists and audio2_exists:
            final_img_pairs.append([img1_file_name, img2_file_name])
            final_audio_pairs.append([audio1_file_name, audio2_file_name])
        else:
            pair_missing_count += 1

    print(f"缺少任意文件的配对数量: {pair_missing_count}")
    print(f"过滤后配对文件数量: {len(final_img_pairs)}")
    print("--- 文件过滤完成 ---")

    all_raw_bboxes = load_all_bboxes_from_vggss_json(args.test_gt_path)

    music_duet_dataset_test = VGGSoundDuetDataset(
        mode='test',
        img_files=final_img_pairs,
        audio_files=final_audio_pairs,
        img_path=img_path,
        flow_path=flow_path,
        audio_path=audio_path,
        concat_num=args.concat_num,
        audio_transform=audio_transform,
        all_raw_bboxes=all_raw_bboxes
    )

    test_loader = DataLoader(
        dataset=music_duet_dataset_test,
        batch_size=1,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers
    )
    print("✅ 测试数据加载器准备完成。")
    return test_loader



if __name__ == "__main__":
    # Get test DataLoader
    test_loader = get_test_dataloader(args)

    print("\n--- 验证测试数据加载 ---")
    all_samples = list(test_loader)
    total_samples = len(all_samples)
    print(f"测试集总样本数: {total_samples}")

    # 随机选取 5 个样本索引
    selected_indices = random.sample(range(total_samples), 5)

    for idx in selected_indices:
        frame_test, flow_test, spectrogram_test, file_ids_test, gt_map_test = all_samples[idx]
        print(f"\n🖼 正在处理样本: {file_ids_test[0]}")
        print(f"Frame shape: {frame_test.shape}, GT Map shape: {gt_map_test.shape}")
        visualize_and_save(frame_test, gt_map_test, file_ids_test[0])


