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
import h5py
from tqdm import tqdm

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
        mid_point = len(samples) / 2
        start_sample = int(mid_point - (duration / 2 * sr))
        end_sample = int(mid_point + (duration / 2 * sr))
        audio = samples[max(0, start_sample):min(len(samples), end_sample)]
    else:
        audio = samples

    audio = audio / 32767.0

    if len(audio) < samplerate * duration:
        n = int(samplerate * duration / len(audio)) + 1
        audio = np.tile(audio, n)
        
    audio = audio[:int(samplerate * duration)]

    frequencies, times, spectrogram = signal.spectrogram(audio, samplerate, nperseg=512, noverlap=274)
    spectrogram = np.log(spectrogram + 1e-7)
    return spectrogram.astype(np.float32)

def load_all_bboxes_from_vggss_json(json_path):
    """
    从 vggss.json 文件加载所有视频的原始边界框信息。
    """
    gt_bboxes_raw = {}
    with open(json_path, 'r') as f:
        annotations = json.load(f)
    for anno in annotations:
        gt_bboxes_raw[anno['file']] = anno['bbox']
    return gt_bboxes_raw

def bbox2gtmap(bboxes_pair, img_width=224, img_height=224):
    """
    将一对边界框列表转换为热力图（Ground Truth Map）。
    """
    gt_map = np.zeros([img_height, img_width * 2], dtype=np.float32)
    
    for xmin, ymin, xmax, ymax in bboxes_pair[0]:
        xmin, ymin, xmax, ymax = int(xmin), int(ymin), int(xmax), int(ymax)
        temp_mask = np.zeros([img_height, img_width], dtype=np.float32)
        temp_mask[ymin:ymax, xmin:xmax] = 1
        gt_map[:, :img_width] += temp_mask
    
    for xmin, ymin, xmax, ymax in bboxes_pair[1]:
        xmin, ymin, xmax, ymax = int(xmin), int(ymin), int(xmax), int(ymax)
        temp_mask = np.zeros([img_height, img_width], dtype=np.float32)
        temp_mask[ymin:ymax, xmin:xmax] = 1
        gt_map[:, img_width:] += temp_mask

    gt_map[gt_map > 0] = 1
    return gt_map

# --- 自定义 Dataset 类 ---
class VGGSoundDuetDataset(Dataset):
    def __init__(self, mode, img_files, audio_files, img_path, flow_path, audio_path, concat_num, 
                 audio_transform=None, all_raw_bboxes=None, all_heatmaps=None):
        super().__init__()
        self.mode = mode
        self.audio_path = audio_path
        self.img_path = img_path
        self.flow_path = flow_path
        self.concat_num = concat_num
        self.img_files = img_files
        self.audio_files = audio_files
        self.audio_transform = audio_transform
        self.all_raw_bboxes = all_raw_bboxes 
        self.all_heatmaps = all_heatmaps # 存储加载的热力图数据

        self.img_normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                 std=[0.26862954, 0.26130258, 0.27577711])
        ])
        self.flow_normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

        if self.mode == 'train':
            self.img_resize = transforms.Compose([transforms.Resize(int(224 * 1.1), Image.BICUBIC)])
        else:
            self.img_resize = transforms.Compose([transforms.Resize((224, 224), Image.BICUBIC)])
            
    def _min_max_normalize(self, heatmap_tensor):
        """对单个 PyTorch 张量热力图执行 Min-Max 归一化。"""
        h_min = torch.min(heatmap_tensor)
        h_max = torch.max(heatmap_tensor)
        if h_max - h_min == 0:
            return torch.zeros_like(heatmap_tensor)
        return (heatmap_tensor - h_min) / (h_max - h_min)

    def __getitem__(self, idx):
        img_file_pair = self.img_files[idx]
        audio_file_pair = self.audio_files[idx]
        
        frames_for_processing = []
        flows_x_for_processing = []
        flows_y_for_processing = []
        spectrograms_to_sum = [] 
        
        # 加载第一个样本
        img_file1 = img_file_pair[0]
        audio_file1 = audio_file_pair[0]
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

        # 加载第二个样本
        img_file2 = img_file_pair[1]
        audio_file2 = audio_file_pair[1]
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


        if self.mode == 'train':
            # 应用随机裁剪和水平翻转
            i, j, h, w = transforms.RandomCrop.get_params(frames_for_processing[0], output_size=(224, 224))
            do_flip = random.random() > 0.5

            processed_frames = []
            processed_flows_x = []
            processed_flows_y = []

            for k in range(self.concat_num):
                frame_k = frames_for_processing[k]
                flow_x_k = flows_x_for_processing[k]
                flow_y_k = flows_y_for_processing[k]

                frame_k = TF.crop(frame_k, i, j, h, w)
                flow_x_k = TF.crop(flow_x_k, i, j, h, w)
                flow_y_k = TF.crop(flow_y_k, i, j, h, w)

                if do_flip:
                    frame_k = TF.hflip(frame_k)
                    flow_x_k = TF.hflip(flow_x_k)
                    flow_y_k = TF.hflip(flow_y_k)

                processed_frames.append(self.img_normalize(frame_k))
                processed_flows_x.append(self.flow_normalize(flow_x_k))
                processed_flows_y.append(self.flow_normalize(flow_y_k))
        
        elif self.mode == 'test':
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

        frame = torch.cat(processed_frames, dim=2)
        flow_x = torch.cat(processed_flows_x, dim=2)
        flow_y = torch.cat(processed_flows_y, dim=2)
        flow = torch.cat((flow_x, flow_y), dim=0)

        spectrogram = sum(spectrograms_to_sum) / self.concat_num 
        if spectrogram.dim() == 2:
            spectrogram = spectrogram.unsqueeze(0)

        # 这里的 file_ids 已经包含了 id1 和 id2
        file_ids = f"{base_id1}+{base_id2}"
        
        if self.mode == 'train':
            # 加载 Heatmap1，并进行归一化
            # 使用 file_ids 作为 H5 文件的键
            heatmap_np = self.all_heatmaps.get(file_ids, np.zeros((7, 14)))
            heatmap1_tensor = torch.from_numpy(heatmap_np).float()
            
            # 由于你的 H5 文件中只保存了 Heatmap1，所以这里我们用一个简单的方法来得到 Heatmap2
            # 这里的逻辑可以根据你实际的“不准确”的 Heatmap2 策略来调整
            heatmap2_tensor = 1.0 - heatmap1_tensor

            heatmap1 = heatmap1_tensor
            heatmap2 = heatmap2_tensor
            

            # 在训练模式下，返回 frame, flow, spectrogram, file_ids 和 heatmap1, heatmap2
            return frame, flow, spectrogram, file_ids, heatmap1, heatmap2
        
        elif self.mode == 'test':
            bboxes_src1_raw = self.all_raw_bboxes.get(base_id1, [])
            bboxes_src2_raw = self.all_raw_bboxes.get(base_id2, [])

            bboxes_src1_scaled = [(np.clip(np.array(bbox), 0, 1) * 224).astype(int).tolist() for bbox in bboxes_src1_raw]
            bboxes_src2_scaled = [(np.clip(np.array(bbox), 0, 1) * 224).astype(int).tolist() for bbox in bboxes_src2_raw]

            gt_map = bbox2gtmap([bboxes_src1_scaled, bboxes_src2_scaled])
            gt_map = torch.from_numpy(gt_map).float()
            
            
            heatmap_np = self.all_heatmaps.get(file_ids, np.zeros((7, 14)))
            heatmap1_tensor = torch.from_numpy(heatmap_np).float()
            
            
            
            # 由于你的 H5 文件中只保存了 Heatmap1，所以这里我们用一个简单的方法来得到 Heatmap2
            # 这里的逻辑可以根据你实际的“不准确”的 Heatmap2 策略来调整
            heatmap2_tensor = 1.0 - heatmap1_tensor
            
            #heatmap1 = self._min_max_normalize(heatmap1_tensor)
            #heatmap2 = self._min_max_normalize(heatmap2_tensor)
            heatmap1 = heatmap1_tensor
            heatmap2 = heatmap2_tensor
            
            #print('===check heatmap:==',heatmap1, heatmap2)
            # 测试模式下，返回 gt_map 和占位符
            return frame, flow, spectrogram, file_ids, gt_map, heatmap1, heatmap2


    def __len__(self):
        return len(self.img_files)

# --- Audio Transform ---
audio_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.0], std=[12.0])
])


# --- get_train_dataloader function ---
def get_train_dataloader(args):
    print("\n--- 准备训练数据加载器 ---")
    audio_path = os.path.join(args.train_data_path, "audio/")
    img_path = os.path.join(args.train_data_path, "frames/")
    flow_path = os.path.join(args.train_data_path, "flow/")
    
    print(f"从 H5 文件中加载所有热力图: {args.train_heatmap_path}")
    all_heatmaps = {}
    try:
        with h5py.File(args.train_heatmap_path, 'r') as hf_in:
            for key in tqdm(hf_in.keys(), desc="Loading Heatmaps"):
                all_heatmaps[key] = np.array(hf_in[key]['heatmap1'])
        print(f"✅ 已成功加载 {len(all_heatmaps)} 个热力图。")
    except FileNotFoundError:
        print(f"❌ 错误: 未找到热力图文件 {args.train_heatmap_path}。")
        return None

    print(f"从预定义的组合文件中加载: {args.train_mix_csv_path}")
    paired_data_base_ids = []
    try:
        with open(args.train_mix_csv_path, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2 and row[0].strip() and row[1].strip():
                    id1 = row[0].strip()
                    id2 = row[1].strip()
                    file_id = f"{id1}+{id2}"
                    # 只有当 file_id 在热力图字典中存在时，才保留
                    if file_id in all_heatmaps:
                        paired_data_base_ids.append((id1, id2))
    except FileNotFoundError:
        print(f"❌ 错误: 未找到训练组合文件 {args.train_mix_csv_path}")
        return None
    
    print(f"从 CSV 和 H5 文件中加载到的原始配对数量: {len(paired_data_base_ids)}")

    final_img_pairs = []
    final_audio_pairs = []
    actual_audio_files_full = {f for f in os.listdir(audio_path) if f.endswith('.wav')}
    actual_img_files_full = {f for f in os.listdir(img_path) if f.endswith('.jpg')}
    pair_missing_count = 0
    for id1_full, id2_full in paired_data_base_ids:
        img1_file_name = f"{id1_full}.jpg"
        audio1_file_name = f"{id1_full}.wav"
        img2_file_name = f"{id2_full}.jpg"
        audio2_file_name = f"{id2_full}.wav"

        if (img1_file_name in actual_img_files_full and audio1_file_name in actual_audio_files_full and
            img2_file_name in actual_img_files_full and audio2_file_name in actual_audio_files_full):
            final_img_pairs.append([img1_file_name, img2_file_name])
            final_audio_pairs.append([audio1_file_name, audio2_file_name])
        else:
            pair_missing_count += 1
            
    print(f"缺少任意文件的配对数量: {pair_missing_count}")
    print(f"过滤后配对文件数量: {len(final_img_pairs)}")
    print("--- 文件过滤完成 ---")
    print()

    music_duet_dataset_train = VGGSoundDuetDataset(
        mode='train',
        img_files=final_img_pairs,
        audio_files=final_audio_pairs,
        img_path=img_path,
        flow_path=flow_path,
        audio_path=audio_path,
        concat_num=args.concat_num,
        audio_transform=audio_transform,
        all_raw_bboxes=None,
        all_heatmaps=all_heatmaps
    )

    train_loader = DataLoader(
        dataset=music_duet_dataset_train,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers
    )
    print("✅ 训练数据加载器准备完成。")
    return train_loader

def get_test_dataloader(args):
    print("\n--- 准备测试数据加载器 ---")
    audio_path = os.path.join(args.test_data_path, "audio/")
    img_path = os.path.join(args.test_data_path, "frames/")
    flow_path = os.path.join(args.test_data_path, "flow/")
    
    
    all_heatmaps = {}
    try:
        with h5py.File(args.test_heatmap_path, 'r') as hf_in:
            for key in tqdm(hf_in.keys(), desc="Loading Heatmaps"):
                all_heatmaps[key] = np.array(hf_in[key]['heatmap1'])
        print(f"✅ 已成功加载 {len(all_heatmaps)} 个热力图。")
    except FileNotFoundError:
        print(f"❌ 错误: 未找到热力图文件 {args.test_heatmap_path}。")
        return None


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
        all_raw_bboxes=all_raw_bboxes,
        all_heatmaps=all_heatmaps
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


# --- Configuration class ---
class Args:
    """用于存放所有配置参数的类。"""
    train_data_path = './data/vggss/'
    test_data_path = './data/vggss/'
    trainset = 'vggsound_duet'
    testset = 'vggsound_duet'
    batch_size = 4
    num_workers = 0
    concat_num = 2
    test_gt_path = './metadata/vggss.json'
    train_mix_csv_path = './metadata/all_mix_vggss.csv'
    # 新增热力图文件路径
    train_heatmap_path = './vgg_train_heatmaps_norm.h5'
    test_heatmap_path = './vgg_test_heatmaps_norm.h5'



# --- 主执行入口 ---
if __name__ == "__main__":
    args = Args()
    
    # 获取测试数据加载器
    test_loader = get_test_dataloader(args)
    print("\n--- 验证测试数据加载 ---")
    try:
        first_batch = next(iter(test_loader))
        # 比train多了一个gt_map
        frame_train, flow_train, spectrogram_train, file_ids_train,gt_map, heatmap1_train, heatmap2_train = first_batch
        print(f"训练批次大小: {frame_train.shape[0]}")
        print(f"图像张量形状: {frame_train.shape}")
        print(f"光流张量形状: {flow_train.shape}")
        print(f"声谱图张量形状: {spectrogram_train.shape}")
        print(f"文件 ID: {file_ids_train}")
        print(f"✅ 热力图 1 张量形状: {heatmap1_train.shape}")
        print(f"✅ 热力图 2 张量形状: {heatmap2_train.shape}")
        print(f"✅ gt_map 张量形状: {gt_map.shape}")
    except StopIteration:
        print("❌ 测试加载器为空。")

    # 获取训练数据加载器
    print("\n\n--- 验证训练数据加载 (使用 CSV 文件) ---")
    train_loader = get_train_dataloader(args)
    if train_loader:
        try:
            first_batch = next(iter(train_loader))
            frame_train, flow_train, spectrogram_train, file_ids_train, heatmap1_train, heatmap2_train = first_batch
            #print(heatmap1_train)
            #print(heatmap2_train)
            print(f"训练批次大小: {frame_train.shape[0]}")
            print(f"图像张量形状: {frame_train.shape}")
            print(f"光流张量形状: {flow_train.shape}")
            print(f"声谱图张量形状: {spectrogram_train.shape}")
            print(f"文件 ID: {file_ids_train}")
            print(f"✅ 热力图 1 张量形状: {heatmap1_train.shape}")
            print(f"✅ 热力图 2 张量形状: {heatmap2_train.shape}")

        except StopIteration:
            print("❌ 训练加载器为空。请检查数据路径和文件是否存在。")
'''
--- 验证测试数据加载 ---
训练批次大小: 1
图像张量形状: torch.Size([1, 3, 224, 448])
光流张量形状: torch.Size([1, 2, 224, 448])
声谱图张量形状: torch.Size([1, 1, 257, 276])
文件 ID: ('3MUeg3nD2OU_000120+PeWX2XHqnTw_000043',)
✅ 热力图 1 张量形状: torch.Size([1, 1, 7, 14])
✅ 热力图 2 张量形状: torch.Size([1, 1, 7, 14])
✅ gt_map 张量形状: torch.Size([1, 224, 448])

--- 验证训练数据加载 (使用 CSV 文件) ---

--- 准备训练数据加载器 ---
从 H5 文件中加载所有热力图: ./vgg_train_heatmaps_norm.h5
Loading Heatmaps: 100%|██████████████████████████████████████████████████████████████████| 93035/93035 [00:18<00:00, 5011.48it/s]
✅ 已成功加载 93035 个热力图。
从预定义的组合文件中加载: ./metadata/all_mix_vggss.csv
从 CSV 和 H5 文件中加载到的原始配对数量: 93035
缺少任意文件的配对数量: 0
过滤后配对文件数量: 93035
--- 文件过滤完成 ---

✅ 训练数据加载器准备完成。
训练批次大小: 4
图像张量形状: torch.Size([4, 3, 224, 448])
光流张量形状: torch.Size([4, 2, 224, 448])
声谱图张量形状: torch.Size([4, 1, 257, 276])
文件 ID: ('X0bpha4bNvs_000045+K0Lq-NnKs7c_000010', 'E7jxUVV-keA_000000+q8pYwwWZF-c_000325', 'J0cjnPGleBQ_000030+c-b70nmvK5k_000033', 'QTsQ6sLf0bk_000008+NgODCgV5BEo_000030')
✅ 热力图 1 张量形状: torch.Size([4, 1, 7, 14])
✅ 热力图 2 张量形状: torch.Size([4, 1, 7, 14])
'''