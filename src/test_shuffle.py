#!/usr/bin/env python
# test_shuffle.py

import torch
from model.edsr_quant import QuantConv, channel_shuffle

if __name__ == "__main__":
    # —— ① 验证 groups 生效 —— 
    conv = QuantConv(in_ch=128, out_ch=128, ksize=3, group_channels=8, nbits_w=8, nbits_a=16)
    print("groups:", conv.conv_q.groups, "(should be 128//16=8)")

    # —— ② 验证 channel_shuffle 行为 —— 
    groups = 8
    C, H, W = 128, 8, 16
    x = torch.zeros(1, C, H, W)
    for c in range(C):
        x[0, c] = c
    y = channel_shuffle(x, groups)

    print("原始通道编号：", list(range(C)))
    print("shuffle后通道顺序：", y[0, :, 0, 0].tolist())
