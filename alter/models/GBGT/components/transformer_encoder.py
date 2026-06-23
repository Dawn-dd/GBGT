from torch.nn import TransformerEncoderLayer
import torch.nn as nn
from torch import Tensor
from typing import Optional
import torch.nn.functional as F
# from .granular_attention import GranularAwareMultiHeadAttention


class InterpretableTransformerEncoder(TransformerEncoderLayer):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation=F.relu,
                 layer_norm_eps=1e-5, batch_first=False, norm_first=False,
                 device=None, dtype=None) -> None:
        super().__init__(d_model, nhead, dim_feedforward, dropout, activation,
                         layer_norm_eps, batch_first, norm_first, device, dtype)
        self.attention_weights: Optional[Tensor] = None

    def _sa_block(self, x: Tensor,
                  attn_mask: Optional[Tensor], key_padding_mask: Optional[Tensor]) -> Tensor:
        x, weights = self.self_attn(x, x, x,
                                    attn_mask=attn_mask,
                                    key_padding_mask=key_padding_mask,
                                    need_weights=True)
        self.attention_weights = weights
        return self.dropout1(x)

    def get_attention_weights(self) -> Optional[Tensor]:
        return self.attention_weights

# class GranularInterpretableTransformerEncoder(nn.Module):
#     """
#     支持粒球感知的可解释Transformer编码器
#     """
#     def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, 
#                  activation="relu", layer_norm_eps=1e-5, batch_first=True,
#                  use_granular_attention=True):
#         super().__init__()
        
#         self.use_granular_attention = use_granular_attention
        
#         if use_granular_attention:
#             self.self_attn = GranularAwareMultiHeadAttention(d_model, nhead, dropout)
#         else:
#             self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first)
        
#         # Feed forward network
#         self.linear1 = nn.Linear(d_model, dim_feedforward)
#         self.dropout = nn.Dropout(dropout)
#         self.linear2 = nn.Linear(dim_feedforward, d_model)
        
#         self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
#         self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
        
#         self.activation = _get_activation_fn(activation)
        
#         # 存储注意力权重用于可解释性
#         self.attention_weights = None
    
#     def forward(self, src, granule_assignment=None, src_mask=None, src_key_padding_mask=None):
#         """
#         Args:
#             src: (B, N, d_model)
#             granule_assignment: List[List[int]]
#             src_mask: 标准注意力掩码
#             src_key_padding_mask: 填充掩码
#         """
#         # 自注意力层
#         if self.use_granular_attention:
#             src2, attn_weights = self.self_attn(src, src, src, 
#                                               granule_assignment=granule_assignment,
#                                               attn_mask=src_mask,
#                                               key_padding_mask=src_key_padding_mask)
#             self.attention_weights = attn_weights  # 存储用于可解释性
#         else:
#             src2, attn_weights = self.self_attn(src, src, src,
#                                               attn_mask=src_mask,
#                                               key_padding_mask=src_key_padding_mask,
#                                               need_weights=True)
#             self.attention_weights = attn_weights
        
#         # 第一个残差连接
#         src = src + self.dropout1(src2)
#         src = self.norm1(src)
        
#         # Feed forward network
#         src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        
#         # 第二个残差连接
#         src = src + self.dropout2(src2)
#         src = self.norm2(src)
        
#         return src
    
#     def get_attention_weights(self):
#         """返回最后一次前向传播的注意力权重"""
#         return self.attention_weights

# def _get_activation_fn(activation):
#     """获取激活函数"""
#     if activation == "relu":
#         return F.relu
#     elif activation == "gelu":
#         return F.gelu
#     else:
#         raise RuntimeError(f"activation should be relu/gelu, not {activation}")

# # 为了兼容性，保留原始的InterpretableTransformerEncoder
# class InterpretableTransformerEncoder(GranularInterpretableTransformerEncoder):
#     def __init__(self, *args, **kwargs):
#         # 默认不使用粒球注意力，保持向后兼容
#         kwargs.setdefault('use_granular_attention', False)
#         super().__init__(*args, **kwargs)