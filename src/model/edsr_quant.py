#edsr_quant.py 
#edsr_quant.py

# 预训练权重下载地址（沿用浮点 EDSR），供 --pre_train download 使用
url = {
    'r16f64x2': 'https://cv.snu.ac.kr/research/EDSR/models/edsr_baseline_x2-1bc95232.pt',
    'r16f64x3': 'https://cv.snu.ac.kr/research/EDSR/models/edsr_baseline_x3-abf2a44e.pt',
    'r16f64x4': 'https://cv.snu.ac.kr/research/EDSR/models/edsr_baseline_x4-6b446fab.pt',
    'r32f256x2': 'https://cv.snu.ac.kr/research/EDSR/models/edsr_x2-0edfb8a3.pt',
    'r32f256x3': 'https://cv.snu.ac.kr/research/EDSR/models/edsr_x3-ea3ef2c6.pt',
    'r32f256x4': 'https://cv.snu.ac.kr/research/EDSR/models/edsr_x4-4f62e9ef.pt'
}
from model import common
import torch.nn as nn
import torch
from model.quant_layers import Conv2dLSQ, ActLSQ, Qmodes, conv_init_mode, act_init_mode
from . import quant_layers
quant_layers.conv_init_mode = 'lsq+'
quant_layers.act_init_mode  = 'lsq+'

# 兼容 model.Model 的入口函数
def make_model(args, parent=False):
    return EDSR_Quant(args)

def channel_shuffle(x, groups):
    batch_size, num_channels, height, width = x.size()
    assert num_channels % groups == 0
    channels_per_group = num_channels // groups
    x = x.view(batch_size, groups, channels_per_group, height, width)
    x = x.transpose(1, 2).contiguous()
    x = x.view(batch_size, -1, height, width)
    return x

# 修改 QuantConv 类，确保不使用分组卷积和通道重组
class QuantConv(nn.Module):
    def __init__(self, in_ch, out_ch, ksize, bias=True,
                 stride=1, padding=None,
                 group_channels=1, nbits_w=4, nbits_a=4):
        super().__init__()
        if padding is None:
            padding = ksize // 2

        groups = 1  # 禁用分组卷积，强制为1

        self.conv_q = Conv2dLSQ(
            in_ch, out_ch, ksize,
            stride=stride, padding=padding,
            groups=groups, bias=bias,
            nbits_w=nbits_w, nbits_a=nbits_a
        )
        # 逐通道量化
        self.conv_q.q_mode = Qmodes.kernel_wise

    def forward(self, x):
        x = self.conv_q.quant_act(x)
        x = self.conv_q(x)
        # 禁用通道重组
        # if self.conv_q.groups > 1:
        #     x = channel_shuffle(x, self.conv_q.groups)
        return x


class EDSR_Quant(nn.Module):
    def __init__(self, args):
        super().__init__()
        n_resblocks = args.n_resblocks
        n_feats = args.n_feats
        kernel_size = 3
        scale = args.scale[0]
        url_name = f'r{n_resblocks}f{n_feats}x{scale}'
        self.url = url.get(url_name)
        conv = lambda in_c, out_c, k, bias=True: QuantConv(
            in_c, out_c, k, bias=bias,
            group_channels=1,  # 禁用分组卷积
            nbits_w=getattr(args, 'nbits_w', 4),
            nbits_a=getattr(args, 'nbits_a', 4)
        )

        self.sub_mean = common.MeanShift(args.rgb_range)
        self.add_mean = common.MeanShift(args.rgb_range, sign=1)

        # head
        self.head = nn.Sequential(
            conv(args.n_colors, n_feats, kernel_size, bias=True)
        )

        # body：Residual blocks
        body = []
        act_fn = nn.ReLU(True)  # 与全精度版本对齐，便于浮点预训后再量化
        for _ in range(n_resblocks):
            body.append(common.ResBlock(
                conv, n_feats, kernel_size,
                bias=True, bn=False,
                act=act_fn,
                res_scale=args.res_scale
            ))
        body.append(conv(n_feats, n_feats, kernel_size, bias=True))
        self.body = nn.Sequential(*body)

        # tail：Upsampler + 量化 conv
        m_tail = []
        m_tail.append(common.Upsampler(conv, scale, n_feats, act=False))
        m_tail.append(conv(n_feats, args.n_colors, kernel_size, bias=True))
        self.tail = nn.Sequential(*m_tail)


    def forward(self, x):
        x = self.sub_mean(x)
        x = self.head(x)

        res = self.body(x)
        res = res + x

        x = self.tail(res)
        x = self.add_mean(x)
        return x