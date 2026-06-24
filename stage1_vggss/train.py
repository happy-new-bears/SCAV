import os
import argparse
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm

from model import FlowAttnHardWayModel
from dataloader import get_train_dataloader, Args as DataloaderArgs

def set_seed(seed: int = 1234):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def train(args):
    set_seed(1234)
    device = torch.device("cuda" if torch.cuda.is_available() and args.use_cuda else "cpu")
    print(f"--- 正在使用的设备: {device} ---")

    dataloader_config = DataloaderArgs()
    dataloader_config.train_data_path = args.data_path
    dataloader_config.batch_size = args.batch_size
    dataloader_config.trainset = 'vggsound_duet' 
    dataloader_config.num_workers = 4
    dataloader_config.concat_num = 2
    
    print("--- 正在加载训练数据 ---")
    train_loader = get_train_dataloader(dataloader_config)
    print(f"--- 数据加载完成，每个 epoch 有 {len(train_loader)} 个批次 ---")

    model = FlowAttnHardWayModel(
        flowtype='cnn',
        pretrain_vision=True,
        pretrain_flow=True,
        epsilon_p=0.65, 
        epsilon_n=0.4, 
        tau=0.03
    ).to(device)

    # 根据命令行参数决定是否冻结视觉网络
    if args.freeze_vision: # 这里的逻辑不用变，因为 if 1 等于 True, if 0 等于 False
        print("--- 冻结视觉网络 (imgnet) 的权重 ---")
        model.unfreeze_vision(False)

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=10, gamma=0.1)

    os.makedirs(args.checkpoint_path, exist_ok=True)
    
    print("\n--- 开始训练 ---")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}/{args.epochs}")

        for batch_idx, (frame, flow, spectrogram, _, _) in progress_bar:
            #print(frame.shape,flow.shape,spectrogram.shape) # torch.Size([128, 3, 224, 448]) torch.Size([128, 2, 224, 448]) torch.Size([128, 1, 257, 276])
     
            frame, flow, spectrogram = frame.to(device), flow.to(device), spectrogram.to(device)
            optimizer.zero_grad()
            loss, _ = model(frame, flow, spectrogram)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            progress_bar.set_postfix({'loss': running_loss / (batch_idx + 1)})

        avg_epoch_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch} 完成. 平均损失: {avg_epoch_loss:.4f}, 当前学习率: {scheduler.get_last_lr()[0]:.6f}")
        scheduler.step()

        if epoch % args.save_interval == 0:
            checkpoint_file = os.path.join(args.checkpoint_path, f"model_epoch_{epoch}.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_epoch_loss,
            }, checkpoint_file)
            print(f"已保存模型到: {checkpoint_file}")
    print("--- 训练结束 ---")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="视觉-听觉源定位模型训练脚本")
    
    parser.add_argument('--data_path', type=str,  default='./data/vggss/',help='数据集的根目录路径')
    parser.add_argument('--checkpoint_path', type=str, default='./checkpoints_better_flow', help='保存模型权重的目录')
    parser.add_argument('--use_cuda', action='store_true', default=True, help='是否使用 CUDA 进行训练')

    parser.add_argument('--epochs', type=int, default=50, help='训练的总轮数')
    parser.add_argument('--batch_size', type=int, default=256, help='训练的批次大小')
    parser.add_argument('--lr', type=float, default=1e-3, help='优化器的初始学习率')
    
    # =====> 新增部分 <=====
    parser.add_argument('--freeze_vision', type=int, default=1, choices=[0, 1], help='是否冻结视觉网络 (1 表示冻结, 0 表示不冻结)')
    # =====> 新增结束 <=====
    
    parser.add_argument('--save_interval', type=int, default=5, help='每隔多少个 epoch 保存一次模型')

    args = parser.parse_args()
    train(args)
