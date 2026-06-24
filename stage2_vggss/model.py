import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18
import math
import copy

### 新增 ###
# --- 位置编码模块 ---
class PositionalEncoding2D(nn.Module):
    """
    生成2D正弦/余弦位置编码。
    灵感来源于标准的Transformer实现。
    """
    def __init__(self, d_model: int, height: int, width: int):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"无法为奇数维度 d_model 创建位置编码: {d_model}")
        
        pe = torch.zeros(d_model, height, width)
        d_model_half = d_model // 2
        
        # 用于计算频率的项
        div_term = torch.exp(torch.arange(0., d_model_half, 2) * -(math.log(10000.0) / d_model_half))
        
        # 计算高度（y轴）的位置编码
        pos_h = torch.arange(0., height).unsqueeze(1)
        pe[0:d_model_half:2, :, :] = torch.sin(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)
        pe[1:d_model_half:2, :, :] = torch.cos(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)
        
        # 计算宽度（x轴）的位置编码
        pos_w = torch.arange(0., width).unsqueeze(1)
        pe[d_model_half::2, :, :] = torch.sin(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
        pe[d_model_half+1::2, :, :] = torch.cos(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
        
        # 注册为缓冲区（buffer），使其成为模型状态的一部分，但不是可训练的参数
        self.register_buffer('pe', pe.unsqueeze(0)) # 添加批次维度：[1, C, H, W]

    def forward(self) -> torch.Tensor:
        return self.pe

# --- Stage 2: ASL-Net 高级解耦与定位网络 ---
class VisualDecoupler(nn.Module):
    def __init__(self, d_model: int, nhead: int, num_layers: int):
        super().__init__()
        self.d_model = d_model
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4, batch_first=True)
        # 使用共享权重的Transformer
        self.decoupling_transformer = nn.TransformerEncoder(copy.deepcopy(encoder_layer), num_layers=num_layers)
        
    def forward(self, shared_vis_feat: torch.Tensor, heatmap1: torch.Tensor) -> (torch.Tensor, torch.Tensor):
        B, C, H, W = shared_vis_feat.shape
        
        # 1. 将 heatmap1 调整到与视觉特征图相同的尺寸 
        #print('heatmap1.shape,',heatmap1.shape) # heatmap1.shape, torch.Size([256, 7, 14]) # torch.Size([256, 1, 7, 14])
        if heatmap1.dim() == 3:
            # shape: [B, H_in, W_in] → [B, 1, H_in, W_in]
            heatmap1 = heatmap1.unsqueeze(1)

        heatmap1_resized = F.interpolate(heatmap1, size=(H, W), mode='bilinear', align_corners=False)
        heatmap1_resized = heatmap1_resized.repeat(1, C, 1, 1)

        # 2. 引导式特征分解
        vis_feat1_guided = shared_vis_feat * heatmap1_resized
        vis_feat2_guided = shared_vis_feat * (1 - heatmap1_resized)

        # 3. 将特征展平为序列，送入 Transformer
        vis_feat1_seq = vis_feat1_guided.view(B, C, -1).transpose(1, 2)
        vis_feat2_seq = vis_feat2_guided.view(B, C, -1).transpose(1, 2)
        
        # 4. 共享的 Transformer 分别处理两个分支的特征
        f_v1_seq = self.decoupling_transformer(vis_feat1_seq)
        f_v2_seq = self.decoupling_transformer(vis_feat2_seq)
        
        return f_v1_seq, f_v2_seq

class AudioDecoupler(nn.Module):
    def __init__(self, d_model: int, nhead: int):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, shared_aud_seq: torch.Tensor, f_v1_seq: torch.Tensor, f_v2_seq: torch.Tensor):
        f_a1_seq, _ = self.cross_attn(
            query=shared_aud_seq,
            key=f_v1_seq,
            value=f_v1_seq
        )
        f_a1_seq = self.norm(shared_aud_seq + f_a1_seq)

        f_a2_seq, _ = self.cross_attn(
            query=shared_aud_seq,
            key=f_v2_seq,
            value=f_v2_seq
        )
        f_a2_seq = self.norm(shared_aud_seq + f_a2_seq)

        return f_a1_seq, f_a2_seq

class ASLNet(nn.Module):
    def __init__(self, flowtype='cnn', pretrain_vision=True, pretrain_flow=True, d_model: int = 512, nhead: int = 8, num_layers: int = 4, **kwargs):
        super().__init__()
        
        # --- Stage 1: Backbone Networks ---
        self.flowtype = flowtype
        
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
            self.flowatt = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=False)
            self.attention_proj = nn.Conv2d(512, 512, kernel_size=1)
        else:
            raise ValueError(f"不支持的 flowtype: {self.flowtype}")

        # --- Stage 2: Decoupling and Localization ---
        ### 修改 ###
        # 用于视觉和音频特征的投影层，将它们映射到统一的 d_model 维度空间。
        # 添加 Normalization 层以提高训练稳定性
        self.vis_proj = nn.Conv2d(512, d_model, kernel_size=1)
        self.vis_norm = nn.GroupNorm(num_groups=32, num_channels=d_model)  # GroupNorm 适合 2D 特征图

        self.aud_proj = nn.Linear(512, d_model)
        self.aud_norm = nn.LayerNorm(d_model)

        ### 新增 ###
        # 用于视觉特征图的2D位置编码
        self.pos_encoder = PositionalEncoding2D(d_model=d_model, height=7, width=14)
        
        self.visual_decoupler = VisualDecoupler(d_model=d_model, nhead=nhead, num_layers=num_layers)
        self.audio_decoupler = AudioDecoupler(d_model=d_model, nhead=nhead)
        
        self.loc_loss = nn.BCEWithLogitsLoss()

        ## global loss 新加的内容
        epsilon_p=0.65 
        epsilon_n=0.4
        tau=0.03
        self.epsilon_p = epsilon_p
        self.epsilon_n = epsilon_n
        self.tau = tau

    def unfreeze_vision(self, grad):
        for param in self.imgnet.parameters():
            param.requires_grad = grad
    '''
    def compute_contrastive_loss(self, vis_feat, aud_feat):
        batch_size, C, H, W = vis_feat.shape
        device = vis_feat.device
        mask = (1 - 100 * torch.eye(batch_size, batch_size, device=device))
        heatmap = torch.einsum('bchw,bc->bhw', vis_feat, aud_feat)
        m_pos = torch.sigmoid((heatmap - self.epsilon_p) / self.tau)
        sim1 = (heatmap * m_pos).sum(dim=(1, 2)) / (m_pos.sum(dim=(1, 2)) + 1e-8)
        sim1 = sim1.unsqueeze(1)
        S_ij = torch.einsum('bchw,kc->bkhw', vis_feat, aud_feat)
        Pos_all = torch.sigmoid((S_ij - self.epsilon_p) / self.tau)
        sim = ((Pos_all * S_ij).sum(dim=(2, 3)) / (Pos_all.sum(dim=(2, 3)) + 1e-8)) * mask
        m_neg_un = torch.sigmoid((heatmap - self.epsilon_n) / self.tau)
        m_neg = 1 - m_neg_un
        sim2 = (heatmap * m_neg).sum(dim=(1, 2)) / (m_neg.sum(dim=(1, 2)) + 1e-8)
        sim2 = sim2.unsqueeze(1)
        logits = torch.cat((sim1, sim, sim2), 1) / 0.07
        targets = torch.zeros(logits.shape[0], dtype=torch.long, device=vis_feat.device)
        loss = F.cross_entropy(logits, targets)
        return loss
    '''
    def compute_contrastive_loss(self, vis_feat, aud_feat):
          batch_size, C, H, W = vis_feat.shape
          device = vis_feat.device
    
          heatmap = torch.einsum('bchw,bc->bhw', vis_feat, aud_feat)
          m_pos = torch.sigmoid((heatmap - self.epsilon_p) / self.tau)
          sim1 = (heatmap * m_pos).sum(dim=(1, 2)) / (m_pos.sum(dim=(1, 2)) + 1e-8)
          sim1 = sim1.unsqueeze(1)  # [B, 1]
    
          S_ij = torch.einsum('bchw,kc->bkhw', vis_feat, aud_feat)  # [B, B, H, W]
          Pos_all = torch.sigmoid((S_ij - self.epsilon_p) / self.tau)
          sim_all = (Pos_all * S_ij).sum(dim=(2, 3)) / (Pos_all.sum(dim=(2, 3)) + 1e-8)  # [B, B]
    
          # 只选择非对角线元素（负样本）
          # 方法1: 直接排除对角线
          mask = ~torch.eye(batch_size, dtype=torch.bool, device=device)
          sim_neg = sim_all[mask].view(batch_size, batch_size - 1)  # [B, B-1]
    
          m_neg_un = torch.sigmoid((heatmap - self.epsilon_n) / self.tau)
          m_neg = 1 - m_neg_un
          sim2 = (heatmap * m_neg).sum(dim=(1, 2)) / (m_neg.sum(dim=(1, 2)) + 1e-8)
          sim2 = sim2.unsqueeze(1)  # [B, 1]
    
          # logits: [B, 1 + (B-1) + 1] = [B, B+1]
          logits = torch.cat((sim1, sim_neg, sim2), 1) / 0.07
          targets = torch.zeros(logits.shape[0], dtype=torch.long, device=vis_feat.device)
          loss = F.cross_entropy(logits, targets)
          return loss

    def compute_contrastive_loss_local(self, vis_feat, aud_feat):
        batch_size, C, H, W = vis_feat.shape
        device = vis_feat.device
        mask = (1 - 100 * torch.eye(batch_size, batch_size, device=device))
        heatmap = torch.einsum('bchw,bc->bhw', vis_feat, aud_feat)
        m_pos = torch.sigmoid((heatmap - self.epsilon_p) / self.tau)
        sim1 = (heatmap * m_pos).sum(dim=(1, 2)) / (m_pos.sum(dim=(1, 2)) + 1e-8)
        sim1 = sim1.unsqueeze(1)
        m_neg_un = torch.sigmoid((heatmap - self.epsilon_n) / self.tau)
        m_neg = 1 - m_neg_un
        sim2 = (heatmap * m_neg).sum(dim=(1, 2)) / (m_neg.sum(dim=(1, 2)) + 1e-8)
        sim2 = sim2.unsqueeze(1)
        logits = torch.cat((sim1, sim2), 1) / 0.07
        targets = torch.zeros(logits.shape[0], dtype=torch.long, device=vis_feat.device)
        loss = F.cross_entropy(logits, targets)
        return loss
        
    def forward(self, image, audio, flow, heatmap1, heatmap2):
        B = image.shape[0]
        
        # 1. 共享编码器：提取基础特征
        vis_feat = self.imgnet(image).view(-1, 512, 7, 14)
        aud_feat_map_flat = self.audnet(audio)
        aud_feat_map = aud_feat_map_flat.view(-1, 512, 9, 9)
        aud_feat = self.aud_pool(aud_feat_map).squeeze(dim=-1).squeeze(dim=-1)
        
        if self.flowtype == 'cnn':
            flow_feat = self.flownet(flow).view(-1, 512, 7, 14)
        else:
            raise NotImplementedError("暂不支持此 flowtype")
            
        # 2. 运动-外观特征融合
        batch_size, channels, height, width = vis_feat.shape
        vis_feat_flat = vis_feat.view(batch_size, channels, -1).permute(2, 0, 1)
        flow_feat_flat = flow_feat.view(batch_size, channels, -1).permute(2, 0, 1)
        attention_output, _ = self.flowatt(
            query=vis_feat_flat,
            key=flow_feat_flat,
            value=vis_feat_flat
        )
        attention_map = attention_output.permute(1, 2, 0).view(batch_size, channels, height, width)
        attended_vis_feat = vis_feat + self.attention_proj(attention_map)
        
        ### 修改 ###
        # 3. 将特征投影到统一的 d_model 维度并应用 Normalization
        projected_vis_feat = self.vis_proj(attended_vis_feat)
        projected_vis_feat = self.vis_norm(projected_vis_feat)

        projected_aud_feat = self.aud_proj(aud_feat)
        projected_aud_feat = self.aud_norm(projected_aud_feat)

        ### 修改 ###
        # 4. 立即注入位置编码，确保所有后续操作（包括全局损失计算）都使用带位置信息的特征
        pos_encoding = self.pos_encoder()
        projected_vis_feat_with_pos = projected_vis_feat + pos_encoding

        # 归一化投影后的音频特征，用于损失计算
        projected_aud_feat_norm = F.normalize(projected_aud_feat, p=2, dim=1)

        # 计算全局对比损失（使用带位置编码的特征）
        #loss_global_contrast = self.compute_contrastive_loss(projected_vis_feat_with_pos, projected_aud_feat_norm)

        ### 修改 ###
        # 5. 使用带位置编码的视觉特征进行解耦
        f_v1_seq, f_v2_seq = self.visual_decoupler(projected_vis_feat_with_pos, heatmap1)

        ### 修改 ###
        # 6. 音频解耦（使用投影后的音频特征）
        projected_aud_feat_seq = projected_aud_feat.unsqueeze(1) # [B, 1, d_model]
        f_a1_seq, f_a2_seq = self.audio_decoupler(projected_aud_feat_seq, f_v1_seq, f_v2_seq)

        # 7. 池化解耦后的音频特征
        f_a1 = f_a1_seq.mean(dim=1)
        f_a2 = f_a2_seq.mean(dim=1)

        # 8. 重塑解耦后的视觉特征
        f_v1_map = f_v1_seq.transpose(1, 2).view(B, -1, 7, 14)
        f_v2_map = f_v2_seq.transpose(1, 2).view(B, -1, 7, 14)

        # 9. 计算对比解耦损失
        f_v1_map_norm = F.normalize(f_v1_map, p=2, dim=1)
        f_v2_map_norm = F.normalize(f_v2_map, p=2, dim=1)
        f_a1_norm = F.normalize(f_a1, p=2, dim=1)
        f_a2_norm = F.normalize(f_a2, p=2, dim=1)
        
        loss_contrast1 = self.compute_contrastive_loss_local(f_v1_map_norm, f_a1_norm)
        loss_contrast2 = self.compute_contrastive_loss_local(f_v2_map_norm, f_a2_norm)
        
        contrastive_loss = loss_contrast1 + loss_contrast2
        #total_loss = contrastive_loss + loss_global_contrast
        total_loss = contrastive_loss 
        
        loss_dict = {
            'total_loss': total_loss,
            #'loss_global_contrast': loss_global_contrast,
            'contrastive_loss1': loss_contrast1,
            'contrastive_loss2': loss_contrast2,
        }
        
        decoupled_heatmap1 = torch.einsum('bchw,bc->bhw', f_v1_map_norm , f_a1_norm)
        decoupled_heatmap2 = torch.einsum('bchw,bc->bhw', f_v2_map_norm , f_a2_norm)
        
        return loss_dict, f_a1, f_a2, f_v1_map, f_v2_map, decoupled_heatmap1.detach(), decoupled_heatmap2.detach()