import os
import argparse
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import h5py

# === 导入模型与数据加载器 ===
from model import FlowAttnHardWayModel
from dataloader import get_train_dataloader,get_test_dataloader

# === 归一化函数（来自 generate_mask.py）===
def _min_max_normalize(heatmap_tensor):
    """
    对单个PyTorch张量热力图执行Min-Max归一化。

    Args:
        heatmap_tensor (torch.Tensor): 输入热力图张量，形状可以是 [H, W] 或 [1, H, W]

    Returns:
        torch.Tensor: 归一化后的热力图
    """
    h_min = torch.min(heatmap_tensor)
    h_max = torch.max(heatmap_tensor)
    if h_max - h_min == 0:
        return torch.zeros_like(heatmap_tensor)
    return (heatmap_tensor - h_min) / (h_max - h_min)

# === 精细化定位函数（来自 prepare_for_separation.py）===
def get_two_heatmaps_refined_localization(av_heatmap, vis_feat, epsilon_p=0.65, tau=0.03):
    """
    通过前景-背景对比确定第一个声源的完整区域，再进行抑制，找到第二个声源。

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
    flat_positive = av_heatmap.view(B, -1)
    max_idx_1 = torch.argmax(flat_positive, dim=1)

    seed_feat_1 = torch.stack([logit[i, :, max_idx_1[i]] for i in range(B)], dim=0).view(B, C, 1)

    # 3. 确定第一个声源的完整区域并生成 heatmap_1
    dist_to_seed_1 = F.pairwise_distance(flat_logit_hwc, seed_feat_1.permute(0, 2, 1), p=2)
    dist_to_neg_1 = F.pairwise_distance(flat_logit_hwc, neg_val.unsqueeze(1), p=2)

    object_mask_1 = (dist_to_seed_1 < dist_to_neg_1).view(B, H, W).float().detach()
    heatmap_1 = (dist_to_neg_1 - dist_to_seed_1).view(B, H, W)

    # 4. 抑制第一个声源的完整区域，寻找第二个声源
    temp_av_heatmap = av_heatmap.clone().detach()
    temp_av_heatmap[object_mask_1 > 0] = -1e9

    flat_masked_heatmap = temp_av_heatmap.view(B, -1)
    max_idx_2 = torch.argmax(flat_masked_heatmap, dim=1)

    seed_feat_2 = torch.stack([logit[i, :, max_idx_2[i]] for i in range(B)], dim=0).view(B, C, 1)

    # 5. 生成第二个声源的定位图
    dist_to_seed_2 = F.pairwise_distance(flat_logit_hwc, seed_feat_2.permute(0, 2, 1), p=2)
    dist_to_neg_2 = F.pairwise_distance(flat_logit_hwc, neg_val.unsqueeze(1), p=2)
    heatmap_2 = (dist_to_neg_2 - dist_to_seed_2).view(B, H, W)

    return heatmap_1, heatmap_2

# === 推理并生成归一化热力图（优化版，支持批处理）===
def generate_normalized_heatmaps(train_loader, model, device):
    """
    对训练集进行推理，生成两个声源的热力图并进行归一化。
    优化版：支持 batch_size > 1，对每个样本单独归一化以保证结果一致。

    Args:
        train_loader: 训练数据加载器
        model: 训练好的模型
        device: 运行设备

    Returns:
        dict: 包含每个视频ID的归一化热力图的字典
    """
    model.eval()
    video_results = {}

    with torch.no_grad():
        for batch_idx, (frame, flow, spectrogram, video_id, gt_map) in enumerate(tqdm(train_loader, desc="生成归一化热力图")):
            frame, flow, spectrogram = frame.to(device, non_blocking=True), flow.to(device, non_blocking=True), spectrogram.to(device, non_blocking=True)

            # 模型推理
            _, heatmap = model(frame, flow, spectrogram)
            vis_feat = model.imgnet(frame).view(-1, 512, 7, 14)

            # 获取两个声源的热力图
            heatmap_1, heatmap_2 = get_two_heatmaps_refined_localization(heatmap, vis_feat)

            # 获取当前 batch 的大小
            batch_size = frame.shape[0]

            # 对 batch 中的每个样本单独进行归一化处理
            for i in range(batch_size):
                # 对每个样本单独归一化，确保结果与 batch_size=1 时完全一致
                heatmap_1_normalized = _min_max_normalize(heatmap_1[i])
                heatmap_2_normalized = _min_max_normalize(heatmap_2[i])

                current_video_id = video_id[i]
                video_results[current_video_id] = {
                    'heatmap1': heatmap_1_normalized,
                    'heatmap2': heatmap_2_normalized,
                }

    return video_results

# === 保存结果到HDF5文件 ===
def save_results_to_h5(results_dict, output_h5_file):
    """
    将包含归一化热力图的字典保存为 HDF5 文件。
    每个视频ID对应一个HDF5组，每组包含两个数据集（heatmap1, heatmap2）。

    Args:
        results_dict: 包含热力图的字典
        output_h5_file: 输出文件路径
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

# === 主函数 ===
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="为训练集生成归一化的双声源热力图（Stage 2 的输入）")
    parser.add_argument('--data_path', type=str, default='./data/vggss/', help='数据集的根目录路径')
    parser.add_argument('--checkpoint_path', type=str, default='./checkpoints_better_flow/best-stage1.pth', help='Stage 1 模型权重路径')
    parser.add_argument('--output_h5', type=str, default='./vggss_train_heatmaps_norm.h5', help='输出的 HDF5 文件路径')
    parser.add_argument('--trainset', type=str, default='vggsound_duet')
    parser.add_argument('--test_gt_path', type=str, default='./metadata/vggss.json')
    parser.add_argument('--batch_size', type=int, default=256, help='可根据 GPU 显存调整')
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--concat_num', type=int, default=2)
    parser.add_argument('--seed', type=int, default=1234, help='需与训练时一致以保证配对一致性')
    args = parser.parse_args()

    # 设置与训练相同的随机种子，确保配对一致性
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    print(f"✅ 已设置 random seed = {args.seed} (需与训练保持一致)")

    # dataloader 配置（属性名与 dataloader 期望一致）
    args.train_data_path = args.data_path
    args.test_data_path = args.data_path
    args.testset = args.trainset

    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 1. 加载模型与权重
    model = FlowAttnHardWayModel().to(device)
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint.get('model_state_dict', checkpoint))
    model.eval()
    print("✅ 模型权重加载成功")

    # 2. 加载训练集
    train_loader = get_train_dataloader(args)
    print(f"✅ 训练集共 {len(train_loader)} 个批次")
    print(f"⚡ 配置: batch_size={args.batch_size}, num_workers={args.num_workers}")

    # 3. 生成归一化热力图
    print("\n--- 开始生成归一化热力图 ---")
    video_results = generate_normalized_heatmaps(train_loader, model, device)
    print(f"✅ 共生成 {len(video_results)} 个样本的热力图")

    # 4. 保存到HDF5文件
    save_results_to_h5(video_results, args.output_h5)
    print(f"\n✅ 所有归一化热力图已保存到: {args.output_h5}")

