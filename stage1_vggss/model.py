import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18
import math

# --- 移除不稳定的自定义 Self_Attn 层 ---
# class Self_Attn(nn.Module):
#    ... (已删除) ...

# --- 融合光流注意力的简化模型 (已添加 unfreeze_vision) ---
class FlowAttnHardWayModel(nn.Module):
    def __init__(self, flowtype='cnn', pretrain_vision=True, pretrain_flow=True,
                 epsilon_p=0.65, epsilon_n=0.4, tau=0.03):
        super().__init__()
        
        self.epsilon_p = epsilon_p
        self.epsilon_n = epsilon_n
        self.tau = tau
        self.flowtype = flowtype
        
        print("初始化 FlowAttnHardWayModel (使用 nn.MultiheadAttention 替代):")
        print(f"  - 光流处理类型 (flowtype): {self.flowtype}")

        self.imgnet = resnet18(pretrained=pretrain_vision)
        self.imgnet.avgpool = nn.Identity()
        self.imgnet.fc = nn.Identity()

        self.audnet = resnet18()
        self.audnet.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
        self.audnet.avgpool = nn.Identity()
        self.audnet.fc = nn.Identity()
        self.aud_pool = nn.AdaptiveMaxPool2d((1, 1))
        
        if self.flowtype == 'cnn':
            self.flownet = resnet18(pretrained=pretrain_flow)
            self.flownet.conv1 = nn.Conv2d(2, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
            self.flownet.avgpool = nn.Identity()
            self.flownet.fc = nn.Identity()
            # ---> 核心修改：使用 nn.MultiheadAttention 替代自定义 Self_Attn <---
            # embed_dim = 512, num_heads = 8, batch_first=False 是 MultiheadAttention 的默认设置
            self.flowatt = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=False)
            self.attention_proj = nn.Conv2d(512, 512, kernel_size=1) # 添加一个投影层，用于维度匹配
        elif self.flowtype == 'maxpool':
            # 这里的维度需要根据你的实际输入来调整，如果 maxpool 后的通道数不为 512，则需要修改 embed_dim
            # 注意：nn.MultiheadAttention 不支持直接处理 2-channel 的键，需要先通过一个投影层
            # 但为了简化并解决你当前的核心问题，我建议你主要关注 'cnn' 模式
            raise NotImplementedError("maxpool 模式下使用 MultiheadAttention 需要额外的维度对齐处理，请先使用 'cnn' 模式。")
        else:
            raise ValueError(f"不支持的 flowtype: {self.flowtype}")

    def unfreeze_vision(self, grad):
        """
        辅助函数，用于控制视觉网络(imgnet)的权重是否需要计算梯度。
        Args:
            grad (bool): True 表示解冻（计算梯度），False 表示冻结（不计算梯度）。
        """
        for param in self.imgnet.parameters():
            param.requires_grad = grad
    
    def forward(self, image, flow, audio):
        vis_feat = self.imgnet(image).view(-1, 512, 7, 14) 
        aud_feat_map_flat = self.audnet(audio)
        aud_feat_map = aud_feat_map_flat.view(-1, 512, 9, 9)
        aud_feat = self.aud_pool(aud_feat_map).squeeze(dim=-1).squeeze(dim=-1)
        aud_feat = F.normalize(aud_feat, p=2, dim=1)

        if self.flowtype == 'cnn':
            flow_feat = self.flownet(flow).view(-1, 512, 7, 14)
        else:
            raise NotImplementedError("暂不支持此 flowtype")

        # ---> 核心修改：使用 nn.MultiheadAttention <---
        # 1. 获取特征形状
        batch_size, channels, height, width = vis_feat.shape
        
        # 2. 转换形状以适应 MultiheadAttention: (H*W, B, C)
        vis_feat_flat = vis_feat.view(batch_size, channels, -1).permute(2, 0, 1) # Query and Value
        flow_feat_flat = flow_feat.view(batch_size, channels, -1).permute(2, 0, 1) # Key

        # 3. 计算注意力
        # MultiheadAttention 的输出是 (seq_len, batch_size, embed_dim)
        attention_output, _ = self.flowatt(
            query=vis_feat_flat,
            key=flow_feat_flat,
            value=vis_feat_flat
        )

        # 4. 转换回原来的形状: (B, C, H, W)
        attention_map = attention_output.permute(1, 2, 0).view(batch_size, channels, height, width)

        # 5. 通过投影层，与原始的 vis_feat 相加
        attended_vis_feat = vis_feat + self.attention_proj(attention_map)
        
        attended_vis_feat = F.normalize(attended_vis_feat, p=2, dim=1)
        heatmap = torch.einsum('bchw,bc->bhw', attended_vis_feat, aud_feat)
        loss = self.compute_contrastive_loss(attended_vis_feat, aud_feat, heatmap)
        
        return loss, heatmap.detach()

    def compute_contrastive_loss(self, vis_feat, aud_feat, heatmap):
        # ... (此部分保持不变) ...
        batch_size, C, H, W = vis_feat.shape
        m_pos = torch.sigmoid((heatmap - self.epsilon_p) / self.tau)
        m_neg_un = torch.sigmoid((heatmap - self.epsilon_n) / self.tau)
        m_neg = 1 - m_neg_un
        Pi = (heatmap * m_pos).sum(dim=(1, 2)) / (m_pos.sum(dim=(1, 2)) + 1e-8)
        Ni_hard = (heatmap * m_neg).sum(dim=(1, 2)) / (m_neg.sum(dim=(1, 2)) + 1e-8)
        S_ij = torch.einsum('bchw,kc->bkhw', vis_feat, aud_feat)
        mask = 1 - torch.eye(batch_size, device=vis_feat.device)
        Ni_easy = (S_ij * mask[:, :, None, None]).sum() / (batch_size * (batch_size - 1) * H * W + 1e-8)
        Ni = Ni_hard + Ni_easy
        exp_Pi = torch.exp(Pi)
        exp_Ni = torch.exp(Ni)
        loss = -torch.log(exp_Pi / (exp_Pi + exp_Ni)).mean()
        return loss