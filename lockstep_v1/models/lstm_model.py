"""
models/lstm_model.py
LSTM 疲劳识别模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FatigueLSTM(nn.Module):
    """
    基于 LSTM 的驾驶员疲劳状态识别模型

    输入: (batch_size, seq_len, input_size)
    输出: (batch_size, num_classes)
    """

    def __init__(self, config: dict):
        super(FatigueLSTM, self).__init__()
        cfg = config['model']

        self.input_size    = cfg['input_size']
        self.hidden_size   = cfg['hidden_size']
        self.num_layers    = cfg['num_layers']
        self.num_classes   = cfg['num_classes']
        self.dropout_rate  = cfg['dropout']
        self.bidirectional = cfg.get('bidirectional', False)
        self.directions    = 2 if self.bidirectional else 1

        # ★ 输入归一化：对每个时间步的特征做LayerNorm，减少人际特征量纲差异
        self.input_norm = nn.LayerNorm(self.input_size)

        # LSTM 层
        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout_rate if self.num_layers > 1 else 0,
            bidirectional=self.bidirectional
        )

        feat_dim = self.hidden_size * self.directions

        # ★ 换成 LayerNorm：BatchNorm在小batch/单人测试时不稳定
        self.norm = nn.LayerNorm(feat_dim)

        # ★ 加深FC并增加正则：64→32→num_classes，每层都有Dropout
        self.fc = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(self.dropout_rate * 0.5),   # 最后一层dropout稍小
            nn.Linear(32, self.num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 输入归一化
        x = self.input_norm(x)

        # LSTM
        lstm_out, _ = self.lstm(x)

        # 取最后时间步
        out = lstm_out[:, -1, :]

        # 归一化 + 分类
        out = self.norm(out)
        logits = self.fc(out)
        return logits

    def predict(self, x: torch.Tensor) -> tuple:
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs  = F.softmax(logits, dim=-1)
            pred   = torch.argmax(probs, dim=-1)
        return pred.cpu().numpy(), probs.cpu().numpy()


class AttentionFatigueLSTM(nn.Module):
    """
    带注意力机制的 LSTM 疲劳识别模型（增强版）
    """

    def __init__(self, config: dict):
        super(AttentionFatigueLSTM, self).__init__()
        cfg = config['model']

        self.hidden_size  = cfg['hidden_size']
        self.num_layers   = cfg['num_layers']
        self.num_classes  = cfg['num_classes']
        self.dropout_rate = cfg['dropout']

        # ★ 输入归一化
        self.input_norm = nn.LayerNorm(cfg['input_size'])

        self.lstm = nn.LSTM(
            input_size=cfg['input_size'],
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout_rate if self.num_layers > 1 else 0,
        )

        # 注意力层
        self.attention = nn.Sequential(
            nn.Linear(self.hidden_size, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )

        # ★ LayerNorm 替换 BatchNorm
        self.norm    = nn.LayerNorm(self.hidden_size)
        self.dropout = nn.Dropout(self.dropout_rate)

        self.fc = nn.Sequential(
            nn.Linear(self.hidden_size, 64),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(self.dropout_rate * 0.5),
            nn.Linear(32, self.num_classes)
        )

    def forward(self, x: torch.Tensor) -> tuple:
        x = self.input_norm(x)

        lstm_out, _ = self.lstm(x)          # (batch, seq, hidden)

        attn_scores  = self.attention(lstm_out)        # (batch, seq, 1)
        attn_weights = F.softmax(attn_scores, dim=1)   # (batch, seq, 1)

        context = torch.sum(attn_weights * lstm_out, dim=1)  # (batch, hidden)

        context = self.norm(context)
        context = self.dropout(context)
        logits  = self.fc(context)

        return logits, attn_weights.squeeze(-1)

    def predict(self, x: torch.Tensor) -> tuple:
        self.eval()
        with torch.no_grad():
            logits, attn = self.forward(x)
            probs = F.softmax(logits, dim=-1)
            pred  = torch.argmax(probs, dim=-1)
        return pred.cpu().numpy(), probs.cpu().numpy(), attn.cpu().numpy()
