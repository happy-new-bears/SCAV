import os
import argparse
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from model import ASLNet
from dataloader import get_train_dataloader

def set_seed(seed: int = 1234):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def train(args):
    set_seed(1234)

    if args.use_wandb:
        import wandb
        wandb.init(
            project="audio_loc_project",
            config=args
        )

    device = torch.device("cuda" if torch.cuda.is_available() and args.use_cuda else "cpu")
    print(f"--- 正在使用的设备: {device} ---")

    # 1. 数据加载
    train_loader = get_train_dataloader(args)
    print(f"--- 数据加载完成，每个 epoch 有 {len(train_loader)} 个批次 ---")

    # 2. 模型初始化
    model = ASLNet(
        flowtype='cnn',
        pretrain_vision=True,
        pretrain_flow=True,
        d_model=512,
        nhead=8,
        num_layers=4,
        epsilon_p=0.65,
        epsilon_n=0.4,
        tau=0.03
    ).to(device)

    if args.freeze_vision:
        print("--- 冻结视觉网络 (imgnet) 的权重 ---")
        model.unfreeze_vision(False)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数总数: {total_params / 1e6:.2f} M")

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)

    os.makedirs(args.checkpoint_path, exist_ok=True)

    best_loss = float("inf")
    best_ckpt = os.path.join(args.checkpoint_path, "best-stage2.pth")

    print("\n--- 开始训练 ---")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}/{args.epochs}")

        for batch_idx, (frame, flow, spectrogram, _, heatmap1_pseudo, heatmap2_pseudo) in progress_bar:
            frame, flow, spectrogram = frame.to(device), flow.to(device), spectrogram.to(device)
            heatmap1_pseudo, heatmap2_pseudo = heatmap1_pseudo.to(device), heatmap2_pseudo.to(device)

            optimizer.zero_grad()
            loss_dict, f_a1, f_a2, f_v1_map, f_v2_map, H_pred1, H_pred2 = model(
                frame, spectrogram, flow, heatmap1_pseudo, heatmap2_pseudo
            )
            loss = loss_dict['total_loss']
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()
            progress_bar.set_postfix({'loss': running_loss / (batch_idx + 1)})

        avg_epoch_loss = running_loss / len(train_loader)

        if args.use_wandb:
            import wandb
            wandb.log({
                "avg_epoch_loss": avg_epoch_loss,
                "avg_contrastive_loss1": loss_dict['contrastive_loss1'].item(),
                "avg_contrastive_loss2": loss_dict['contrastive_loss2'].item()
            }, step=epoch)

        scheduler.step(avg_epoch_loss)
        print(f"Epoch {epoch} 完成. 平均损失: {avg_epoch_loss:.4f}, 当前学习率: {optimizer.param_groups[0]['lr']:.6f}")

        if epoch % args.save_interval == 0:
            checkpoint_file = os.path.join(args.checkpoint_path, f"model_epoch_{epoch}.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_epoch_loss,
            }, checkpoint_file)
            print(f"已保存模型到: {checkpoint_file}")

        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_epoch_loss,
            }, best_ckpt)
            print(f"更新最佳模型: {best_ckpt} (loss={best_loss:.4f})")

    print("--- 训练结束 ---")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Stage 2 音频-视觉分离与定位模型训练脚本")

    parser.add_argument('--train_data_path', type=str, default='./data/vggss/', help='数据集的根目录路径')
    parser.add_argument('--train_heatmap_path', type=str, default='./vggss_train_heatmaps_norm.h5',
                        help='Stage 1 导出的训练集热力图 H5 文件路径')
    parser.add_argument('--train_mix_csv_path', type=str, default='./metadata/all_mix_vggss.csv',
                        help='训练样本配对 CSV 文件路径（由 generate_train_csv.py 生成）')
    parser.add_argument('--checkpoint_path', type=str, default='./checkpoints_s2', help='保存模型权重的目录')

    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--save_interval', type=int, default=5)
    parser.add_argument('--freeze_vision', type=int, default=1, choices=[0, 1])
    parser.add_argument('--trainset', type=str, default='vggsound_duet')
    parser.add_argument('--concat_num', type=int, default=2)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--use_cuda', action='store_true', default=True)
    parser.add_argument('--use_wandb', action='store_true', default=False,
                        help='是否启用 Weights & Biases 日志记录')

    args = parser.parse_args()
    train(args)
