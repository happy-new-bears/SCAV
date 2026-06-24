import os
import argparse
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import cv2
import json
import pickle
from sklearn import metrics
import matplotlib.pyplot as plt

from model import FlowAttnHardWayModel
from dataloader import get_test_dataloader, denormalize_tensor

def inverse_normalize(tensor):
    
    mean = [0.48145466, 0.4578275, 0.40821073]
    std = [0.26862954, 0.26130258, 0.27577711]
    return denormalize_tensor(tensor, mean=mean, std=std)

def normalize_img(value, vmax=None, vmin=None):
    
    vmin = value.min() if vmin is None else vmin
    vmax = value.max() if vmax is None else vmax
    if not (vmax - vmin) == 0:
        value = (value - vmin) / (vmax - vmin)
    return value

def tensor_to_cv2_img(img_tensor):
    
    img_np = img_tensor.permute(1, 2, 0).cpu().numpy()
    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min()) * 255
    img_np = img_np.astype(np.uint8)
    img_cv2 = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    return img_cv2

def load_segmentation_mask(mask_path, target_size=(224, 224)):
    
    if not os.path.exists(mask_path):
        return None

    try:
        with open(mask_path, 'rb') as f:
            mask = pickle.load(f)

        if mask.ndim == 3:
            mask = mask[:, :, 0]

        mask_resized = cv2.resize(mask, (target_size[1], target_size[0]),
                                  interpolation=cv2.INTER_NEAREST)

        mask_resized = (mask_resized > 0.5).astype(np.float32)

        return mask_resized

    except Exception as e:
        print(f"错误: 加载mask失败 {mask_path}: {e}")
        return None

def create_dual_gt_map(mask1, mask2):
    
    gt_map = np.concatenate([mask1, mask2], axis=1)
    return gt_map

class DualSourceEvaluator(object):
    

    def __init__(self, results_dir='./results', threshold_ratio=0.2):
        super(DualSourceEvaluator, self).__init__()

        self.iou_list = []
        self.ap_list = []
        self.piap_list = []

        self.results_dir = results_dir
        self.threshold_ratio = threshold_ratio
        os.makedirs(results_dir, exist_ok=True)

    def cal_IoU(self, pred, gt):
        

        threshold = self.threshold_ratio * np.max(pred)

        pred_binary = (pred >= threshold).astype(np.float32)

        intersection = np.sum(pred_binary * gt)
        union = np.sum(gt) + np.sum(pred_binary * (gt == 0))
        iou = intersection / (union + 1e-8)

        return iou

    def calc_AP(self, pred, gt):
        
        y_true = gt.reshape(-1)
        y_score = pred.reshape(-1)

        if y_true.sum() == 0:
            return None

        try:
            ap = metrics.average_precision_score(y_true, y_score)
            return ap
        except ValueError:
            return None

    def calc_PIAP(self, pred_maps_list, gt_maps_list):
        

        avg_pred = np.mean(pred_maps_list, axis=0)

        merged_gt = np.clip(np.sum(gt_maps_list, axis=0), 0, 1)

        y_true = merged_gt.reshape(-1)
        y_score = avg_pred.reshape(-1)

        if y_true.sum() == 0:
            return None

        try:
            piap = metrics.average_precision_score(y_true, y_score)
            return piap
        except ValueError:
            return None

    def cal_AUC(self, ciou_list):
        
        if len(ciou_list) == 0:
            return 0.0

        thresholds = [0.05 * i for i in range(21)]  # 0.00, 0.05, ..., 1.00
        recalls = []

        for thr in thresholds:
            recall = np.sum(np.array(ciou_list) >= thr) / len(ciou_list)
            recalls.append(recall)

        auc = metrics.auc(thresholds, recalls)
        return auc

    def update(self, pred1, pred2, gt1, gt2):
        

        iou1 = self.cal_IoU(pred1, gt1)
        iou2 = self.cal_IoU(pred2, gt2)

        self.iou_list.extend([iou1, iou2])

        ap1 = self.calc_AP(pred1, gt1)
        ap2 = self.calc_AP(pred2, gt2)
        if ap1 is not None:
            self.ap_list.append(ap1)
        if ap2 is not None:
            self.ap_list.append(ap2)

        piap = self.calc_PIAP([pred1, pred2], [gt1, gt2])
        if piap is not None:
            self.piap_list.append(piap)

    def finalize(self):
        

        iou_array = np.array(self.iou_list)
        ciou_01 = np.sum(iou_array >= 0.1) / len(iou_array) if len(iou_array) > 0 else 0.0
        ciou_03 = np.sum(iou_array >= 0.3) / len(iou_array) if len(iou_array) > 0 else 0.0
        ciou_05 = np.sum(iou_array >= 0.5) / len(iou_array) if len(iou_array) > 0 else 0.0

        results = {
            'CAP': np.mean(self.ap_list) * 100 if self.ap_list else 0.0,
            'PIAP': np.mean(self.piap_list) * 100 if self.piap_list else 0.0,
            'AUC': self.cal_AUC(self.iou_list) * 100,
            'CIoU@0.1': ciou_01 * 100,
            'CIoU@0.3': ciou_03 * 100,
            'CIoU@0.5': ciou_05 * 100,
        }
        return results

    def save_results(self, results, filename='metrics_seg.txt'):
        
        save_path = os.path.join(self.results_dir, filename)
        with open(save_path, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write(f"Stage1 双声源音视频定位评估结果（Seg Mask, threshold_ratio={self.threshold_ratio:.2f})\n")
            f.write("=" * 60 + "\n\n")

            f.write("核心指标:\n")
            f.write("-" * 60 + "\n")
            f.write(f"Threshold Ratio:  {self.threshold_ratio:.2f}\n")
            f.write(f"CAP (%):          {results['CAP']:.2f}\n")
            f.write(f"PIAP (%):         {results['PIAP']:.2f}\n")
            f.write(f"AUC (%):          {results['AUC']:.2f}\n")
            f.write(f"CIoU@0.1 (%):     {results['CIoU@0.1']:.2f}\n")
            f.write(f"CIoU@0.3 (%):     {results['CIoU@0.3']:.2f}\n")
            f.write(f"CIoU@0.5 (%):     {results['CIoU@0.5']:.2f}\n")
            f.write("-" * 60 + "\n\n")

            f.write("注释:\n")
            f.write("- CAP: Class-Aware AP (Per-Source AP平均值)\n")
            f.write("- PIAP: Permutation-Invariant AP (平均预测 vs 合并GT)\n")
            f.write("- AUC: Area Under Curve (基于source级别的IoU)\n")
            f.write("- CIoU@X: IoU >= X的source比例\n")
            f.write("  (每个source单独计算IoU，不求平均)\n")
            f.write("- GT来源: Segmentation Mask (pkl格式)\n")
            f.write("=" * 60 + "\n")

        print(f"结果已保存到: {save_path}")

def visualize_dual_source(original_img, pred1, pred2, gt1, gt2, save_path, title=""):
    

    img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

    pred1_color = cv2.applyColorMap((pred1 * 255).astype(np.uint8), cv2.COLORMAP_JET)
    pred2_color = cv2.applyColorMap((pred2 * 255).astype(np.uint8), cv2.COLORMAP_JET)

    overlay1 = cv2.addWeighted(original_img, 0.5, pred1_color, 0.5, 0)
    overlay2 = cv2.addWeighted(original_img, 0.5, pred2_color, 0.5, 0)

    contours1, _ = cv2.findContours(gt1.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours2, _ = cv2.findContours(gt2.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    gt1_img = original_img.copy()
    gt2_img = original_img.copy()
    cv2.drawContours(gt1_img, contours1, -1, (0, 255, 0), 2)
    cv2.drawContours(gt2_img, contours2, -1, (0, 0, 255), 2)

    overlay1_rgb = cv2.cvtColor(overlay1, cv2.COLOR_BGR2RGB)
    overlay2_rgb = cv2.cvtColor(overlay2, cv2.COLOR_BGR2RGB)
    gt1_rgb = cv2.cvtColor(gt1_img, cv2.COLOR_BGR2RGB)
    gt2_rgb = cv2.cvtColor(gt2_img, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    axes[0, 0].imshow(overlay1_rgb)
    axes[0, 0].set_title("Predicted Heatmap (Same for both sources)", fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(overlay2_rgb)
    axes[0, 1].set_title("Predicted Heatmap (Same for both sources)", fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')

    axes[1, 0].imshow(gt1_rgb)
    axes[1, 0].set_title("Ground Truth 1 (Seg Mask)", fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(gt2_rgb)
    axes[1, 1].set_title("Ground Truth 2 (Seg Mask)", fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')

    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def evaluate_model(test_loader, model, args, threshold_ratio=0.2):
    
    model.eval()
    device = args.device
    evaluator = DualSourceEvaluator(results_dir=args.results_dir, threshold_ratio=threshold_ratio)

    video_results = {}
    missing_masks = []

    print(f"\n{'='*60}")
    print(f"开始评估（Seg Mask, threshold_ratio={threshold_ratio:.2f}）...")
    print(f"{'='*60}\n")

    with torch.no_grad():
        for batch_idx, (frame, flow, spectrogram, video_id, gt_map_bbox) in enumerate(tqdm(test_loader, desc=f"评估进度(τ={threshold_ratio:.2f})")):

            frame = frame.to(device)
            flow = flow.to(device)
            spectrogram = spectrogram.to(device)

            loss, heatmap = model(frame, flow, spectrogram)

            heatmap1 = heatmap
            heatmap2 = heatmap

            heatmap1_resized = F.interpolate(
                heatmap1.unsqueeze(1), size=(224, 448),
                mode='bicubic', align_corners=False
            ).squeeze(1)
            heatmap2_resized = F.interpolate(
                heatmap2.unsqueeze(1), size=(224, 448),
                mode='bicubic', align_corners=False
            ).squeeze(1)

            heatmap1_np = heatmap1_resized.cpu().numpy()
            heatmap2_np = heatmap2_resized.cpu().numpy()

            for i in range(frame.shape[0]):
                vid = video_id[i]

                if '+' in vid:
                    id1, id2 = vid.split('+')
                else:
                    print(f"警告: video_id格式不正确: {vid}")
                    continue

                mask1_path = os.path.join(args.seg_mask_path, f"{id1}.pkl")
                mask2_path = os.path.join(args.seg_mask_path, f"{id2}.pkl")

                mask1 = load_segmentation_mask(mask1_path, target_size=(224, 224))
                mask2 = load_segmentation_mask(mask2_path, target_size=(224, 224))

                if mask1 is None:
                    missing_masks.append(mask1_path)
                    continue
                if mask2 is None:
                    missing_masks.append(mask2_path)
                    continue

                gt_left = mask1
                gt_right = mask2

                gt1_padded = np.concatenate([gt_left, np.zeros((224, 224))], axis=1)
                gt2_padded = np.concatenate([np.zeros((224, 224)), gt_right], axis=1)

                pred1 = normalize_img(heatmap1_np[i])
                pred2 = normalize_img(heatmap2_np[i])

                iou_11 = evaluator.cal_IoU(pred1, gt1_padded)
                iou_22 = evaluator.cal_IoU(pred2, gt2_padded)
                iou_12 = evaluator.cal_IoU(pred1, gt2_padded)
                iou_21 = evaluator.cal_IoU(pred2, gt1_padded)

                match1_score = iou_11 + iou_22
                match2_score = iou_12 + iou_21

                if match1_score >= match2_score:
                    matched_pred1, matched_pred2 = pred1, pred2
                    matched_gt1, matched_gt2 = gt1_padded, gt2_padded
                else:
                    matched_pred1, matched_pred2 = pred1, pred2
                    matched_gt1, matched_gt2 = gt2_padded, gt1_padded

                evaluator.update(matched_pred1, matched_pred2, matched_gt1, matched_gt2)

                video_results[vid] = {
                    'pred1': matched_pred1,
                    'pred2': matched_pred2,
                    'gt1': matched_gt1,
                    'gt2': matched_gt2,
                    'frame': frame[i]
                }

    final_results = evaluator.finalize()

    evaluator.save_results(final_results, filename=f'metrics_seg_threshold_{threshold_ratio:.2f}.txt')

    if missing_masks:
        unique_missing = list(set(missing_masks))
        print(f"\n警告: 有 {len(unique_missing)} 个mask文件缺失")
        print(f"跳过了 {len(missing_masks)} 个样本（因为缺失mask）")

    print(f"\n实际评估样本数: {len(video_results)}")

    return final_results, video_results

def visualize_all_samples(video_results, args, max_samples=None):
    
    viz_dir = os.path.join(args.results_dir, 'visualizations_seg')
    os.makedirs(viz_dir, exist_ok=True)

    total_samples = len(video_results)
    if max_samples is None:
        max_samples = total_samples
        print(f"\n{'='*60}")
        print(f"开始可视化所有测试集样本（共{total_samples}个）...")
        print(f"{'='*60}\n")
    else:
        print(f"\n{'='*60}")
        print(f"开始可视化（最多{max_samples}个样本，共{total_samples}个）...")
        print(f"{'='*60}\n")

    count = 0
    for vid, data in tqdm(video_results.items(), desc="可视化进度", total=min(max_samples, total_samples)):
        if count >= max_samples:
            break

        img = tensor_to_cv2_img(data['frame'])

        save_path = os.path.join(viz_dir, f"{vid}.jpg")
        visualize_dual_source(
            img, data['pred1'], data['pred2'],
            data['gt1'], data['gt2'],
            save_path, title=f"Video: {vid}"
        )

        count += 1

    print(f"✅ 可视化完成，共保存 {count} 个样本到: {viz_dir}")

def main():
    parser = argparse.ArgumentParser(description="Stage1 双声源音视频定位评估（Seg Mask - Threshold搜索）")

    parser.add_argument('--testset', type=str, default='vggsound_duet')
    parser.add_argument('--test_data_path', type=str,
                       default='./data/vggss/')
    parser.add_argument('--test_gt_path', type=str, default='./metadata/vggss.json')

    parser.add_argument('--seg_mask_path', type=str,
                       default='./data/vggss/seg_mask',
                       help='Segmentation mask文件夹路径（pkl格式）')

    parser.add_argument('--checkpoint_path', type=str, default='./checkpoints_better_flow/best-stage1.pth')

    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--concat_num', type=int, default=2)
    parser.add_argument('--use_cuda', action='store_true', default=True)

    parser.add_argument('--results_dir', type=str, default='./eval_results_stage1_seg_threshold_search')
    parser.add_argument('--max_visualize', type=int, default=None,
                       help='最多可视化的样本数（默认None表示可视化所有测试集）')

    parser.add_argument('--threshold_min', type=float, default=0.6,
                       help='最小threshold值（默认0.1）')
    parser.add_argument('--threshold_max', type=float, default=0.6,
                       help='最大threshold值（默认0.8）')
    parser.add_argument('--threshold_step', type=float, default=0.05,
                       help='threshold步长（默认0.05）')

    args = parser.parse_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() and args.use_cuda else "cpu")

    print(f"\n{'='*60}")
    print("Stage1 双声源音视频定位评估系统（Seg Mask - Threshold搜索）")
    print(f"{'='*60}")
    print(f"设备: {args.device}")
    print(f"检查点: {args.checkpoint_path}")
    print(f"Seg Mask路径: {args.seg_mask_path}")
    print(f"结果目录: {args.results_dir}")
    print(f"Threshold范围: [{args.threshold_min:.2f}, {args.threshold_max:.2f}]，步长: {args.threshold_step:.2f}")
    print(f"{'='*60}\n")

    if not os.path.exists(args.seg_mask_path):
        print(f"错误: Segmentation mask路径不存在: {args.seg_mask_path}")
        return

    print("📦 加载 Stage1 模型 (FlowAttnHardWayModel)...")
    model = FlowAttnHardWayModel(
        flowtype='cnn',
        pretrain_vision=True,
        pretrain_flow=True,
        epsilon_p=0.65,
        epsilon_n=0.4,
        tau=0.03
    ).to(args.device)

    try:
        checkpoint = torch.load(args.checkpoint_path, map_location=args.device)
        model.load_state_dict(checkpoint.get('model_state_dict', checkpoint))
        print("✅ 模型加载成功\n")
    except FileNotFoundError:
        print(f"❌ 错误: 未找到检查点文件 {args.checkpoint_path}")
        return

    print("📊 加载测试数据...")
    test_loader = get_test_dataloader(args)
    if test_loader is None:
        print("❌ 数据加载失败")
        return
    print(f"✅ 数据加载成功，共 {len(test_loader)} 个批次\n")

    threshold_list = np.arange(args.threshold_min, args.threshold_max + args.threshold_step/2, args.threshold_step)
    threshold_list = [round(t, 2) for t in threshold_list]

    print(f"📋 Threshold列表: {threshold_list}")
    print(f"   共 {len(threshold_list)} 个threshold值\n")

    all_results = {}

    print(f"\n{'='*60}")
    print("开始Threshold搜索...")
    print(f"{'='*60}\n")

    for threshold_ratio in threshold_list:
        print(f"\n{'='*60}")
        print(f"正在评估 threshold_ratio = {threshold_ratio:.2f}")
        print(f"{'='*60}\n")

        final_results, video_results = evaluate_model(test_loader, model, args, threshold_ratio=threshold_ratio)

        all_results[threshold_ratio] = final_results

        print(f"\n📈 Threshold={threshold_ratio:.2f} 的评估结果:")
        print(f"   CAP (%):       {final_results['CAP']:.2f}")
        print(f"   PIAP (%):      {final_results['PIAP']:.2f}")
        print(f"   AUC (%):       {final_results['AUC']:.2f}")
        print(f"   CIoU@0.1 (%): {final_results['CIoU@0.1']:.2f}")
        print(f"   CIoU@0.3 (%): {final_results['CIoU@0.3']:.2f}")
        print(f"   CIoU@0.5 (%): {final_results['CIoU@0.5']:.2f}")

    summary_path = os.path.join(args.results_dir, 'threshold_search_summary_seg.txt')
    with open(summary_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("Stage1 双声源音视频定位评估 - Threshold搜索汇总结果（Seg Mask）\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"{'Threshold':<12} {'CAP(%)':<10} {'PIAP(%)':<10} {'AUC(%)':<10} {'cIoU@0.1':<10} {'cIoU@0.3':<10} {'cIoU@0.5':<10}\n")
        f.write("-" * 80 + "\n")

        for threshold_ratio in threshold_list:
            results = all_results[threshold_ratio]
            f.write(f"{threshold_ratio:<12.2f} "
                   f"{results['CAP']:<10.2f} "
                   f"{results['PIAP']:<10.2f} "
                   f"{results['AUC']:<10.2f} "
                   f"{results['CIoU@0.1']:<10.2f} "
                   f"{results['CIoU@0.3']:<10.2f} "
                   f"{results['CIoU@0.5']:<10.2f}\n")

        f.write("-" * 80 + "\n\n")

        f.write("最佳Threshold:\n")
        f.write("-" * 80 + "\n")

        metrics_names = ['CAP', 'PIAP', 'AUC', 'CIoU@0.1', 'CIoU@0.3', 'CIoU@0.5']
        for metric_name in metrics_names:
            best_threshold = max(all_results.keys(), key=lambda t: all_results[t][metric_name])
            best_value = all_results[best_threshold][metric_name]
            f.write(f"{metric_name:<15}: threshold={best_threshold:.2f}, value={best_value:.2f}%\n")

        f.write("=" * 80 + "\n")

    print(f"\n{'='*60}")
    print("✅ Threshold搜索完成！")
    print(f"{'='*60}")
    print(f"汇总结果已保存到: {summary_path}")
    print(f"\n所有结果文件保存在: {args.results_dir}")

    print(f"\n{'='*80}")
    print("📊 Threshold搜索汇总（Seg Mask）:")
    print(f"{'='*80}")
    print(f"{'Threshold':<12} {'CAP(%)':<10} {'PIAP(%)':<10} {'AUC(%)':<10} {'cIoU@0.1':<10} {'cIoU@0.3':<10} {'cIoU@0.5':<10}")
    print("-" * 80)
    for threshold_ratio in threshold_list:
        results = all_results[threshold_ratio]
        print(f"{threshold_ratio:<12.2f} "
              f"{results['CAP']:<10.2f} "
              f"{results['PIAP']:<10.2f} "
              f"{results['AUC']:<10.2f} "
              f"{results['CIoU@0.1']:<10.2f} "
              f"{results['CIoU@0.3']:<10.2f} "
              f"{results['CIoU@0.5']:<10.2f}")
    print("=" * 80 + "\n")

    print("\n最佳Threshold:")
    print("-" * 80)
    for metric_name in metrics_names:
        best_threshold = max(all_results.keys(), key=lambda t: all_results[t][metric_name])
        best_value = all_results[best_threshold][metric_name]
        print(f"{metric_name:<15}: threshold={best_threshold:.2f}, value={best_value:.2f}%")
    print("=" * 80)

if __name__ == '__main__':
    main()
