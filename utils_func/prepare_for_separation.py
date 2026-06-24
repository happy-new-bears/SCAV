# 计算训练集的基于localization的heatmap

import os
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import cv2
import os
import json
import torch
from torch.optim import *
import numpy as np
from tqdm import tqdm
from sklearn import metrics
import math
import cv2
import torch.distributed as dist
import sklearn
import torch.nn.functional as F
import torchvision

from torch.optim import *
import numpy as np
from tqdm import tqdm
from sklearn import metrics
import math
import cv2
import torch.distributed as dist
import sklearn
import torch.nn.functional as F

import h5py



# === 导入模型与数据加载器 ===
from model_hardway import FlowAttnHardWayModel
from dataloader import get_test_dataloader,get_train_dataloader


# === 推理流程 ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#device = "cpu"
print(f"使用设备: {device}")

# 1. 加载模型与权重
checkpoint_path = 'checkpoints_new/best-stage1.pth'
model = FlowAttnHardWayModel().to(device)
checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint.get('model_state_dict', checkpoint))
model.eval()
print("模型权重加载成功")

# 2. 加载测试集

class Args:
    """用于存放所有配置参数的类。"""
    train_data_path = '/bask/projects/j/jiaoj-rep-learn/huhan/data-download-GPU-version/vggss/'
    test_data_path = '/bask/projects/j/jiaoj-rep-learn/huhan/data-download-GPU-version/vggss/'
    trainset = 'vggsound_duet'
    testset = 'vggsound_duet'
    batch_size = 1
    num_workers = 0
    concat_num = 2
    test_gt_path = './metadata/vggss.json'


dataloader_config = Args()
train_loader = get_train_dataloader(dataloader_config)
print(f"测试集共 {len(train_loader)} 个样本，除以batch之后的结果") # 


def get_two_heatmaps_refined_localization(av_heatmap, vis_feat, epsilon_p=0.65, tau=0.03):
    """
    更新后的代码，先通过前景-背景对比确定第一个声源的完整区域，再进行抑制。
    
    Args:
        av_heatmap (torch.Tensor): 从你的模型中得到的 PosLogits，形状为 [B, H, W]。
        vis_feat (torch.Tensor): 形状为 [B, C, H, W] 的视觉特征。
        epsilon_p (float): 用于 Sigmoid 的阈值。
        tau (float): Sigmoid 的温度参数。
        
    Returns:
        tuple: (heatmap_1, heatmap_2)，两个声源的定位图。
    """
    assert av_heatmap.dim() == 3, "av_heatmap 形状应为 [B, H, W]"
    assert vis_feat.dim() == 4, "vis_feat 形状应为 [B, C, H, W]"

    B, C, H, W = vis_feat.shape
    
    # 1. 计算 Audio-Aware 的视觉特征图 (logit) 和背景负样本 (neg_val)
    Pos = torch.sigmoid((av_heatmap - epsilon_p) / tau)
    Neg = 1 - Pos
    
    flat_vis_feat = vis_feat.view(B, C, -1)
    flat_av_heatmap = av_heatmap.view(B, 1, -1)
    flat_neg_mask = Neg.view(B, 1, -1)

    logit = flat_vis_feat * flat_av_heatmap
    neg_val = (logit * flat_neg_mask).mean(dim=2, keepdim=False)
    
    flat_logit_hwc = logit.permute(0, 2, 1)

    # 2. 寻找第一个声源
    # 在 PosLogits (av_heatmap) 上寻找最强峰值作为种子
    flat_positive = av_heatmap.view(B, -1)
    max_idx_1 = torch.argmax(flat_positive, dim=1)
    
    seed_feat_1 = torch.stack([logit[i, :, max_idx_1[i]] for i in range(B)], dim=0).view(B, C, 1)

    # 3. 确定第一个声源的完整区域并生成 heatmap_1
    # 通过对比与种子和背景的距离来确定区域
    dist_to_seed_1 = F.pairwise_distance(flat_logit_hwc, seed_feat_1.permute(0, 2, 1), p=2)
    dist_to_neg_1 = F.pairwise_distance(flat_logit_hwc, neg_val.unsqueeze(1), p=2)
    
    # 根据你的代码逻辑 pos = dist_to_logit < dist_to_zero
    # 我们创建一个硬掩码来表示第一个声源的完整区域
    object_mask_1 = (dist_to_seed_1 < dist_to_neg_1).view(B, H, W).float().detach()
    
    # 生成第一个声源的定位图
    heatmap_1 = (dist_to_neg_1 - dist_to_seed_1).view(B, H, W)
    
    # 4. 抑制第一个声源的完整区域，寻找第二个声源
    # 使用这个完整的区域掩码来抑制 av_heatmap
    # 我们用一个硬掩码，将第一个声源区域设为负无穷
    temp_av_heatmap = av_heatmap.clone().detach()
    temp_av_heatmap[object_mask_1 > 0] = -1e9
    
    # 在抑制后的 heatmap 上寻找第二个声源的种子
    flat_masked_heatmap = temp_av_heatmap.view(B, -1)
    max_idx_2 = torch.argmax(flat_masked_heatmap, dim=1)
    
    seed_feat_2 = torch.stack([logit[i, :, max_idx_2[i]] for i in range(B)], dim=0).view(B, C, 1)
    
    # 5. 生成第二个声源的定位图
    dist_to_seed_2 = F.pairwise_distance(flat_logit_hwc, seed_feat_2.permute(0, 2, 1), p=2)
    dist_to_neg_2 = F.pairwise_distance(flat_logit_hwc, neg_val.unsqueeze(1), p=2)
    heatmap_2 = (dist_to_neg_2 - dist_to_seed_2).view(B, H, W)
    
    return heatmap_1, heatmap_2


def trainset_evaluator(test_loader, model, args):
    """
    更新后的推理及评估函数。
    手动汇总最佳匹配结果，并返回包含每个视频ID详细结果的字典。
    增加了对“无正类样本”警告的捕获和处理。
    """
    model.train(False)
    device = args.device

    
    # 用于存储每个视频ID评估结果的字典
    video_results = {}

    for batch_idx, (frame, flow, spectrogram, video_id, gt_map) in enumerate(tqdm(test_loader, desc="推理中")):
        frame, flow, spectrogram = frame.to(device), flow.to(device), spectrogram.to(device)
        
        with torch.no_grad():
            _, heatmap = model(frame, flow, spectrogram)
            vis_feat = model.imgnet(frame).view(-1, 512, 7, 14)
            heatmap_1, heatmap_2 = get_two_heatmaps_refined_localization(heatmap, vis_feat)
            current_video_id = video_id[0] # 因为batchsize为1
            video_results[current_video_id] = {
                'heatmap1':heatmap_1,
                'heatmap2':heatmap_2,
            }
    return video_results

# 这是一个使用示例，你需要根据你的实际情况调整
class Args:
     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
     #device = 'cpu'
# # 假设你的 test_loader, model 等已经定义
args = Args()
video_results = trainset_evaluator(train_loader, model, args)


# --- 新增的代码：使用 h5py 保存结果 ---

def save_results_to_h5(results_dict, output_h5_file):
    """
    将包含 PyTorch 张量的字典保存为 HDF5 文件。
    每个视频ID对应一个HDF5组，每组包含两个数据集（heatmap1, heatmap2）。
    """
    print(f"正在将结果保存到 {output_h5_file}...")
    with h5py.File(output_h5_file, 'w') as h5_file:
        for video_id, data in tqdm(results_dict.items(), desc="保存到HDF5"):
            # 将张量转换为 NumPy 数组
            heatmap1_np = data['heatmap1'].cpu().numpy()
            heatmap2_np = data['heatmap2'].cpu().numpy()

            # 为每个视频ID创建一个组 (Group)
            video_group = h5_file.create_group(str(video_id))
            
            # 在组内创建数据集 (Dataset) 并保存热力图数据
            video_group.create_dataset('heatmap1', data=heatmap1_np, compression="gzip")
            video_group.create_dataset('heatmap2', data=heatmap2_np, compression="gzip")
    
    print("结果保存完成！")

# 指定保存路径
output_h5_path = 'vgg_train_heatmaps.h5'

# 调用保存函数
save_results_to_h5(video_results, output_h5_path)

# --- 如果你需要加载数据，可以这样做 ---

def load_results_from_h5(input_h5_file):
    """
    从 HDF5 文件中加载结果到字典。
    """
    loaded_results = {}
    print(f"正在从 {input_h5_file} 加载数据...")
    with h5py.File(input_h5_file, 'r') as h5_file:
        # 遍历HDF5文件中的所有组（即视频ID）
        for video_id in h5_file.keys():
            video_group = h5_file[video_id]
            
            # 加载数据集并转换为 PyTorch 张量
            heatmap1_np = np.array(video_group['heatmap1'])
            heatmap2_np = np.array(video_group['heatmap2'])
            
            # 将 NumPy 数组转换回 PyTorch 张量
            heatmap1_tensor = torch.from_numpy(heatmap1_np)
            heatmap2_tensor = torch.from_numpy(heatmap2_np)
            
            loaded_results[video_id] = {
                'heatmap1': heatmap1_tensor,
                'heatmap2': heatmap2_tensor,
            }
    print("数据加载完成！")
    return loaded_results