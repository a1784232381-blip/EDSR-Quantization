# main.py

import torch
import utility
import data
import model as model_module
import loss
from option import args
from trainer import Trainer
from model import quant_layers
from model.edsr_quant import QuantConv, channel_shuffle
def main():
    # 设置随机种子
    torch.manual_seed(args.seed)
    # 初始化 checkpoint
    checkpoint = utility.checkpoint(args)

    # 从命令行或配置读取预热 epoch 和激活校准 batch 数
    # 假设 option.py 中已定义 --warmup_epochs, --act_calib_batches 等参数
    setattr(quant_layers, 'act_calib_batches', getattr(args, 'act_calib_batches', 20))
    setattr(quant_layers, 'warmup_epochs', getattr(args, 'warmup_epochs', 2))

    # 确保 conv_init_mode 和 act_init_mode 在 quant_layers 中已设置为 'lsq+'
    # (quant_layers 模块内部会使用这些全局变量)
    # 例如在 quant_layers.py 顶部已有：
    #   act_init_mode = 'lsq+'
    #   conv_init_mode = 'lsq+'
    #   linear_init_mode = 'lsq+'

    if args.data_test == ['video']:
        from videotester import VideoTester
        model = model_module.Model(args, checkpoint)
        t = VideoTester(args, model, checkpoint)
        t.test()
    else:
        if checkpoint.ok:
            loader = data.Data(args)
            _model = model_module.Model(args, checkpoint)

            # 打印 QuantConv 配置（可选）
         
            '''print(">>> 验证所有 QuantConv 的 groups 和 shuffle 行为")
            for name, m in _model.model.named_modules():
                if isinstance(m, QuantConv):
                    g = m.conv_q.groups
                    out_ch = m.conv_q.out_channels
                    print(f"{name}: groups = {g}, out_ch//group_ch = {out_ch}//{out_ch//g} = {g}")'''

            _loss = loss.Loss(args, checkpoint) if not args.test_only else None
            # 将 warmup_epochs 传递给 Trainer
            t = Trainer(args, loader, _model, _loss, checkpoint,
            warmup_epochs=args.warmup_epochs)

            while not t.terminate():
                t.train()
                t.test()

            checkpoint.done()

if __name__ == '__main__':
    main()




#quant_layers.py
#quant_layers.py 这一文件实现了基于【LSQ（Learned Step Size Quantization）】的全套量化感知训练组件，并提供了若干辅助工具函数，其主要功能和结构可分为几大模块：

'''  基类：_Conv2dQ / _LinearQ / _ActQ
    三者分别继承自 nn.Conv2d、nn.Linear、nn.Module：
    接收参数 nbits, mode（layer_wise 或 kernel_wise）等
    自动创建并维护可学习的量化步长 alpha（对权重或激活做缩放因子）
    支持“整层统一量化”或“按输出通道（kernel-wise）量化”  '''

#核心 LSQ 实现：FunLSQ + ActLSQ + Conv2dLSQ + LinearLSQ
#3.1 FunLSQ
#一个自定义 autograd.Function，在 forward 中：在 backward 中，为权重和 alpha 提供了精确的梯度计算——对 alpha 做“量化误差”引导的梯度累加。
#3.2 ActLSQ（激活量化）
'''继承自 _ActQ，forward 流程：
初始化（init_state==0）时，基于输入分布自动设定 alpha（可选 LSQ、Max、LSQ+ 初始化）
量化时调用
采用梯度缩放 g = 1 / sqrt(N·Qp)，确保训练稳定'''
#3.3Conv2dLSQ（卷积量化）
'''继承自 _Conv2dQ，forward 流程与 ActLSQ 类似：
可选先量化激活（self.quant_act(x)）
初始化（同上）设定权重量化步长 alpha
量化权重
w_q = round_pass((self.weight/alpha).clamp(Qn,Qp)) * alpha
整数卷积：F.conv2d(x, w_q, …)'''
#代码中曾尝试对通道每 16 通道一组手工切分计算（见被注释部分），但最终分组卷积是由 groups 参数配合上层 Conv2dGroup/Conv2dShuffle 实现。

#4. 如何配合上层网络使用
'''1.训练阶段：
在 models.py 中，所有卷积、激活都被替换为 Conv2dLSQ + ActLSQ，网络在反向传播中同时学习权重和量化步长 alpha。
2.部署阶段：
build_new_model.py 会将训练好的 alpha 固定下来，用 ConvLayer.set_weight(weight/α) 和 MultiAddLayer（融合 BN）等替换训练模块，从而得到只含基本算子的高效推理图。'''



# model/quant_layers.py

import math
from enum import Enum
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch.nn.parameter import Parameter

# LSQ 初始化模式，使用 LSQ+，可在外部覆盖
act_init_mode = 'lsq+'
conv_init_mode = 'lsq+'
linear_init_mode = 'lsq+'

# calibration 批次数，会在 main.py 中覆盖
act_calib_batches = 20
# warmup_epochs 由 Trainer 逻辑使用，此处定义以便引用
warmup_epochs = 0

class Qmodes(Enum):
    layer_wise = 1
    kernel_wise = 2

def grad_scale(x, scale):
    y = x
    y_grad = x * scale
    return y.detach() - y_grad.detach() + y_grad

def round_pass(x):
    y = x.round()
    y_grad = x
    return y.detach() - y_grad.detach() + y_grad

def get_default_kwargs_q(kwargs_q, layer_type):
    default = {'nbits': 4}
    if isinstance(layer_type, _Conv2dQ):
        default.update({'mode': Qmodes.kernel_wise})
    elif isinstance(layer_type, _LinearQ):
        pass
    elif isinstance(layer_type, _ActQ):
        pass
    else:
        assert NotImplementedError
        return
    for k, v in default.items():
        if k not in kwargs_q:
            kwargs_q[k] = v
    return kwargs_q

class _Conv2dQ(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1, bias=True, **kwargs_q):
        super(_Conv2dQ, self).__init__(in_channels, out_channels, kernel_size, stride=stride,
                                        padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.kwargs_q = get_default_kwargs_q(kwargs_q, layer_type=self)
        self.nbits = kwargs_q.get('nbits', 4)
        if self.nbits < 0:
            self.register_parameter('alpha', None)
            return
        self.q_mode = kwargs_q.get('mode', Qmodes.layer_wise)
        if self.q_mode == Qmodes.kernel_wise:
            # 每输出通道一个 alpha，形状 (out_channels,1,1,1)
            self.alpha = Parameter(torch.Tensor(out_channels).view(out_channels, 1, 1, 1))
        else:
            # layer-wise
            self.alpha = Parameter(torch.Tensor(1))
        # init_state 用于标记 alpha 是否已初始化，0 表示未初始化
        self.register_buffer('init_state', torch.zeros(1))
        # 权重噪声注入标志和强度
        self.inject_weight_noise = False
        self.weight_noise_scale = 1.0

    def extra_repr(self):
        s = super(_Conv2dQ, self).extra_repr()
        if self.alpha is None:
            return f"{s}, fake"
        return f"{s}, nbits={self.nbits}, mode={self.q_mode.name}"

    # 裁剪辅助接口
    def clip_weight(self, clip_val):
        # 硬裁剪所有权重到 [-clip_val, clip_val]
        with torch.no_grad():
            self.weight.data.clamp_(min=-clip_val, max=clip_val)

    def clip_weight_norm(self, threshold):
        # 通道级范数裁剪：若某通道范数超过 threshold，则缩放
        with torch.no_grad():
            w = self.weight.data
            oc = w.shape[0]
            w_flat = w.view(oc, -1)
            norms = w_flat.norm(p=2, dim=1)
            for idx in range(oc):
                if norms[idx] > threshold:
                    scale = threshold / (norms[idx] + 1e-12)
                    w[idx] = w[idx] * scale

class _LinearQ(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, **kwargs_q):
        super(_LinearQ, self).__init__(in_features=in_features, out_features=out_features, bias=bias)
        self.kwargs_q = get_default_kwargs_q(kwargs_q, layer_type=self)
        self.nbits = kwargs_q.get('nbits', 4)
        if self.nbits < 0:
            self.register_parameter('alpha', None)
            return
        self.alpha = Parameter(torch.Tensor(1))
        self.register_buffer('init_state', torch.zeros(1))
        # 权重噪声注入标志和强度
        self.inject_weight_noise = False
        self.weight_noise_scale = 1.0

    def extra_repr(self):
        s = super(_LinearQ, self).extra_repr()
        if self.alpha is None:
            return f"{s}, fake"
        return f"{s}, nbits={self.nbits}"

    def clip_weight(self, clip_val):
        with torch.no_grad():
            self.weight.data.clamp_(min=-clip_val, max=clip_val)

    def clip_weight_norm(self, threshold):
        with torch.no_grad():
            w = self.weight.data
            norms = w.norm(p=2, dim=1)
            for idx in range(w.shape[0]):
                if norms[idx] > threshold:
                    scale = threshold / (norms[idx] + 1e-12)
                    w[idx] = w[idx] * scale

class _ActQ(nn.Module):
    def __init__(self, **kwargs_q):
        super(_ActQ, self).__init__()
        self.kwargs_q = get_default_kwargs_q(kwargs_q, layer_type=self)
        self.nbits = kwargs_q.get('nbits', 4)
        if self.nbits < 0:
            self.register_parameter('alpha', None)
            return
        self.alpha = Parameter(torch.Tensor(1))
        # init_state 用于激活校准阶段：0 表示尚未开始；1~act_calib_batches 表示累计中；-1 表示校准完成
        self.register_buffer('init_state', torch.zeros(1))
        # signed 标志
        self.register_buffer('signed', torch.zeros(1))
        # calibration 累计 buffer
        self.register_buffer('running_sum', torch.zeros(1))
        self.register_buffer('running_sqsum', torch.zeros(1))
        self.register_buffer('running_count', torch.zeros(1))
        # 激活噪声注入标志和强度
        self.inject_act_noise = False
        self.act_noise_scale = 1.0
        # Offset 支持：可训练 offset
        self.learn_offset = False
        # offset 参数
        self.offset = Parameter(torch.zeros(1))
        self.register_buffer('offset_init', torch.zeros(1))
        # 保存 alpha 初始化值，用于正则等
        self.alpha_init = None
        # 保存激活用于正则时使用
        self.need_save_for_reg = False
        self.last_x = None
        self.last_x_q = None
        # 硬剪裁支持 (l, u)
        self.clip_l = None
        self.clip_u = None
        self.use_hard_clip = False

    def set_alpha_init(self, alpha_val):
        if self.alpha is None:
            return
        with torch.no_grad():
            val = torch.tensor(alpha_val, device=self.alpha.device, dtype=self.alpha.dtype)
            if self.alpha.shape != val.shape:
                if val.numel() == 1:
                    self.alpha.data.fill_(val.item())
                else:
                    raise ValueError(f"alpha_val shape {val.shape} 与 ActLSQ.alpha shape {self.alpha.shape} 不匹配")
            else:
                self.alpha.data.copy_(val)
        self.alpha_init = self.alpha.detach().clone()

    def set_offset_init(self, offset_val):
        if not self.learn_offset:
            return
        with torch.no_grad():
            val = torch.tensor(offset_val, device=self.offset.device, dtype=self.offset.dtype)
            if self.offset.shape != val.shape:
                if val.numel() == 1:
                    self.offset.data.fill_(val.item())
                else:
                    raise ValueError(f"offset_val shape {val.shape} 与 ActLSQ.offset shape {self.offset.shape} 不匹配")
            else:
                self.offset.data.copy_(val)
        self.offset_init = self.offset.detach().clone()

class ActLSQ(_ActQ):
    def __init__(self, nbits_a=4, **kwargs):
        super(ActLSQ, self).__init__(nbits=nbits_a)
        self.calib_batches = act_calib_batches
        # disable_act_quant 标志默认 False，由 Trainer 控制

    def forward(self, x):
        # 如果禁用量化或无 alpha，直接返回
        if getattr(self, 'disable_act_quant', False) or self.alpha is None:
            return x

        # 硬剪裁 (early stage)
        if self.training and self.clip_l is not None and self.clip_u is not None and getattr(self, 'use_hard_clip', False):
            x = x.clamp(self.clip_l, self.clip_u)

        # 判断 signed
        if x.min() < -1e-5:
            self.signed.data.fill_(1)

        # calibration 阶段启动
        if self.training and int(self.init_state.item()) == 0:
            self.init_state.fill_(1)
            self.running_sum.zero_()
            self.running_sqsum.zero_()
            self.running_count.zero_()

        # calibration 累计
        if self.training and 1 <= int(self.init_state.item()) <= self.calib_batches:
            data = x.detach().reshape(-1)
            self.running_sum += data.sum()
            self.running_sqsum += (data * data).sum()
            self.running_count += data.numel()
            if int(self.init_state.item()) == self.calib_batches:
                # 完成校准，初始化 alpha (LSQ+)，除非已有外部初始化
                mean = self.running_sum / self.running_count
                var = self.running_sqsum / self.running_count - mean * mean
                std = torch.sqrt(var.clamp(min=1e-6))
                if self.signed == 1:
                    self.Qn = -2 ** (self.nbits - 1)
                    self.Qp = 2 ** (self.nbits - 1) - 1
                else:
                    self.Qn = 0
                    self.Qp = 2 ** self.nbits - 1
                init_val = torch.max(mean - 3*std, mean + 3*std)
                if init_val <= 0:
                    init_val = torch.tensor(1.0, device=init_val.device)
                if self.alpha_init is None:
                    self.alpha.data.copy_(init_val / (2 ** (self.nbits - 1)))
                # offset 初始化通常由 Trainer 在外部设置，无需在这里重复
                self.init_state.fill_(-1)
            else:
                self.init_state.fill_(int(self.init_state.item()) + 1)
            # 校准阶段返回原始激活，不量化
            return x

        # calibration 完成或 eval：执行量化
        if not hasattr(self, 'Qp'):
            if x.min() < -1e-5:
                self.signed.data.fill_(1)
            if self.signed == 1:
                self.Qn = -2 ** (self.nbits - 1)
                self.Qp = 2 ** (self.nbits - 1) - 1
            else:
                self.Qn = 0
                self.Qp = 2 ** self.nbits - 1

        # 激活噪声注入 (warmup 期，Trainer 控制 inject_act_noise)
        if self.training and getattr(self, 'inject_act_noise', False):
            # 噪声幅度: uniform(-alpha/2, +alpha/2) * act_noise_scale
            alpha_det = self.alpha.detach()
            noise = (torch.rand_like(x) - 0.5) * alpha_det * self.act_noise_scale
            x = x + noise

        # 量化带 offset
        g = 1.0 / math.sqrt(x.numel() * self.Qp)
        alpha = grad_scale(self.alpha, g)
        if self.learn_offset:
            offset = grad_scale(self.offset, g)
        else:
            # 如果不学习 offset，可保持 offset=0 或由 Trainer 预先设置固定 offset: self.offset 已是 buffer/param
            offset = self.offset.detach() if hasattr(self, 'offset') else 0.0

        x_off = x - offset
        x_hat = round_pass((x_off / alpha).clamp(self.Qn, self.Qp))
        x_q = x_hat * alpha + offset

        # 保存原始/量化激活用于正则（如需要）
        if self.training and getattr(self, 'need_save_for_reg', False):
            self.last_x = x.detach()
            self.last_x_q = x_q.detach()

        return x_q

class Conv2dLSQ(_Conv2dQ):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1, bias=True, nbits_w=8, nbits_a=8, quant_act=True, **kwargs):
        super(Conv2dLSQ, self).__init__(
            in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias,
            nbits=nbits_w)
        if quant_act:
            self.quant_act = ActLSQ(nbits_a)
        else:
            self.quant_act = None

        # 量化范围常量
        self.Qn = -2 ** (self.nbits - 1)
        self.Qp = 2 ** (self.nbits - 1) - 1
        # disable_weight_quant 标志可在 Trainer 预热阶段设置
        # 权重噪声注入
        self.inject_weight_noise = False
        self.weight_noise_scale = 1.0

    def forward(self, x):
        # 激活量化或校准
        if self.quant_act is not None:
            x = self.quant_act(x)

        # 预热阶段跳过权重量化，但可注入噪声
        if getattr(self, 'disable_weight_quant', False):
            if getattr(self, 'inject_weight_noise', False) and self.alpha is not None:
                alpha_w = self.alpha.detach()
                noise = (torch.rand_like(self.weight) - 0.5) * alpha_w * self.weight_noise_scale
                w_noisy = self.weight + noise
                return F.conv2d(x, w_noisy, self.bias, self.stride,
                                self.padding, self.dilation, self.groups)
            else:
                return F.conv2d(x, self.weight, self.bias, self.stride,
                                self.padding, self.dilation, self.groups)

        # fake quant 模式或 alpha None，也跳过
        if self.alpha is None:
            return F.conv2d(x, self.weight, self.bias, self.stride,
                            self.padding, self.dilation, self.groups)

        # 权重量化初始化（第一次 forward，init_state==0）
        if self.training and self.init_state == 0:
            # LSQ+ 初始化
            if conv_init_mode == 'lsq':
                self.alpha.data.copy_(2 * self.weight.abs().mean() / math.sqrt(self.Qp))
            elif conv_init_mode == 'max':
                self.alpha.data.copy_(self.weight.abs().max() / (2 ** (self.nbits - 1)))
            elif conv_init_mode == 'lsq+':
                mean = self.weight.mean()
                std = torch.sqrt(self.weight.var())
                init_val = torch.max(mean - 3*std, mean + 3*std)
                if init_val <= 0:
                    init_val = torch.tensor(1.0, device=init_val.device)
                self.alpha.data.copy_(init_val / (2 ** (self.nbits - 1)))
            else:
                raise Exception("Unknown conv_init_mode")
            self.init_state.fill_(1)

        # 量化权重并卷积
        g = 1.0 / math.sqrt(self.weight.numel() * self.Qp)
        alpha = grad_scale(self.alpha, g)
        w_q = round_pass((self.weight / alpha).clamp(self.Qn, self.Qp)) * alpha
        return F.conv2d(x, w_q, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)

    def forward_fp32(self, x):
        return F.conv2d(x, self.weight, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)

    def forward_fuse(self, x, weight, bias):
        if self.quant_act is not None:
            x = self.quant_act(x)
        if getattr(self, 'disable_weight_quant', False) or self.alpha is None:
            return F.conv2d(x, weight, bias, self.stride,
                            self.padding, self.dilation, self.groups)
        # 初始化 alpha 如果 init_state==0
        Qn = -2 ** (self.nbits - 1)
        Qp = 2 ** (self.nbits - 1) - 1
        if self.training and self.init_state == 0:
            self.alpha.data.copy_(2 * weight.abs().mean() / math.sqrt(Qp))
            self.init_state.fill_(1)
        g = 1.0 / math.sqrt(weight.numel() * Qp)
        alpha = grad_scale(self.alpha, g)
        w_q = round_pass((weight / alpha).clamp(Qn, Qp)) * alpha
        return F.conv2d(x, w_q, bias, self.stride,
                        self.padding, self.dilation, self.groups)

class LinearLSQ(_LinearQ):
    def __init__(self, in_features, out_features, bias=True, nbits_w=4, nbits_a=4, **kwargs):
        super(LinearLSQ, self).__init__(in_features=in_features,
                                        out_features=out_features, bias=bias, nbits=nbits_w)
        self.quant_act = ActLSQ(nbits_a)
        self.Qn = -2 ** (self.nbits - 1)
        self.Qp = 2 ** (self.nbits - 1) - 1
        # 权重噪声注入标志和强度
        self.inject_weight_noise = False
        self.weight_noise_scale = 1.0

    def forward(self, x):
        # 激活量化或校准
        x = self.quant_act(x)
        # 预热阶段若 disable，则浮点或加噪声
        if getattr(self, 'disable_weight_quant', False):
            if getattr(self, 'inject_weight_noise', False) and self.alpha is not None:
                alpha_w = self.alpha.detach()
                noise = (torch.rand_like(self.weight) - 0.5) * alpha_w * self.weight_noise_scale
                w_noisy = self.weight + noise
                return F.linear(x, w_noisy, self.bias)
            else:
                return F.linear(x, self.weight, self.bias)
        if self.alpha is None:
            return F.linear(x, self.weight, self.bias)
        # 权重量化初始化
        if self.training and self.init_state == 0:
            if linear_init_mode == 'lsq':
                self.alpha.data.copy_(2 * self.weight.abs().mean() / math.sqrt(self.Qp))
            elif linear_init_mode == 'max':
                self.alpha.data.copy_(self.weight.abs().max() / (2 ** (self.nbits - 1)))
            elif linear_init_mode == 'lsq+':
                mean = self.weight.mean()
                std = torch.sqrt(self.weight.var())
                init_val = torch.max(mean - 3*std, mean + 3*std)
                if init_val <= 0:
                    init_val = torch.tensor(1.0, device=init_val.device)
                self.alpha.data.copy_(init_val / (2 ** (self.nbits - 1)))
            else:
                raise Exception("Unknown linear_init_mode")
            self.init_state.fill_(1)
        # 权重量化并线性
        g = 1.0 / math.sqrt(self.weight.numel() * self.Qp)
        alpha = grad_scale(self.alpha, g)
        w_q = round_pass((self.weight / alpha).clamp(self.Qn, self.Qp)) * alpha
        return F.linear(x, w_q, self.bias)




#edsr_quant.py
from model import common
import torch.nn as nn
import torch
from model.quant_layers import Conv2dLSQ, ActLSQ, Qmodes, conv_init_mode, act_init_mode
from . import quant_layers
quant_layers.conv_init_mode = 'lsq+'
quant_layers.act_init_mode  = 'lsq+'

def channel_shuffle(x, groups):
    batch_size, num_channels, height, width = x.size()
    assert num_channels % groups == 0
    channels_per_group = num_channels // groups
    x = x.view(batch_size, groups, channels_per_group, height, width)
    x = x.transpose(1, 2).contiguous()
    x = x.view(batch_size, -1, height, width)
    return x

class QuantConv(nn.Module):
    def __init__(self, in_ch, out_ch, ksize, bias=True,
                 stride=1, padding=None,
                 group_channels=16, nbits_w=4, nbits_a=4):
        super().__init__()
        if padding is None:
            padding = ksize // 2

        groups = out_ch // group_channels
        if groups < 1 or in_ch < groups or (in_ch % groups != 0):
            groups = 1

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
        if self.conv_q.groups > 1:
            x = channel_shuffle(x, self.conv_q.groups)
        return x

class EDSR_Quant(nn.Module):
    def __init__(self, args):
        super().__init__()
        n_resblocks = args.n_resblocks
        n_feats     = args.n_feats
        kernel_size = 3
        scale       = args.scale[0]
        conv = lambda in_c, out_c, k, bias=True: QuantConv(
            in_c, out_c, k, bias=bias,
            group_channels=getattr(args, 'group_channels', 16),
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
        for _ in range(n_resblocks):
            body.append(common.ResBlock(
                conv, n_feats, kernel_size,
                bias=True, bn=False,
                act=nn.Identity(),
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



#trainer.py
# trainer.py

import os
import math
from decimal import Decimal

import torch
import torch.nn.utils as utils
from tqdm import tqdm

import utility
import model.quant_layers as quant_layers  # 用于检测 Conv2dLSQ/LinearLSQ/ActLSQ

class Trainer():
    def __init__(self, args, loader, my_model, my_loss, ckp, warmup_epochs=0):
        self.args = args
        self.scale = args.scale
        self.ckp = ckp
        self.loader_train = loader.loader_train
        self.loader_test = loader.loader_test
        self.model = my_model
        self.loss = my_loss
        self.optimizer = utility.make_optimizer(args, self.model)

        # 接收 warmup_epochs 参数
        self.warmup_epochs = warmup_epochs
        # 用于跟踪当前 epoch，从 0 开始
        self.current_epoch = 0
        # 记录 warmup 结束后最佳 PSNR
        self.best_psnr_after_warmup = -1e9

        if self.args.load != '':
            self.optimizer.load(ckp.dir, epoch=len(ckp.log))

        self.error_last = 1e8

        # 在初始化时，为所有 ActLSQ 层设置注入噪声参数、offset 学习标志（初始 False）等
        # act_noise_scale 可从 args 读取
        act_noise_scale = getattr(args, 'act_noise_scale', 1.0)
        for name, module in self.model.named_modules():
            if isinstance(module, quant_layers.ActLSQ):
                # 1) Warmup 期间注入噪声
                module.inject_act_noise = True
                module.act_noise_scale = act_noise_scale
                # 2) 初始不学习 offset，待 Warmup 结束后开启
                module.learn_offset = False
                # 如果 offset 已存在 param，可初始化为 0
                with torch.no_grad():
                    if hasattr(module, 'offset'):
                        module.offset.data.zero_()
                # 不做硬剪裁或离线初始化，此处 offset 从 0 学习
                module.clip_l = None
                module.clip_u = None
                module.use_hard_clip = False

    def train(self):
        self.loss.step()
        epoch = self.optimizer.get_last_epoch() + 1
        lr = self.optimizer.get_last_lr()

        self.ckp.write_log(
            '[Epoch {}]\tLearning rate: {:.2e}'.format(epoch, Decimal(lr))
        )
        self.loss.start_log()
        self.model.train()
        timer_data, timer_model = utility.timer(), utility.timer()
        self.loader_train.dataset.set_scale(0)

        # 在每个 epoch 开始时，根据 current_epoch 决定是否禁用/启用量化、噪声注入、offset 学习等
        for m in self.model.modules():
            # Conv2dLSQ / LinearLSQ: 权重量化控制
            if isinstance(m, quant_layers.Conv2dLSQ) or isinstance(m, quant_layers.LinearLSQ):
                if self.current_epoch < self.warmup_epochs:
                    # Warmup 期跳过真实量化
                    setattr(m, 'disable_weight_quant', True)
                    # 如果需要，也可注入权重噪声，类似： m.inject_weight_noise = True
                elif self.current_epoch == self.warmup_epochs:
                    # 刚结束 Warmup：启用真实量化，重置 init_state
                    if hasattr(m, 'disable_weight_quant'):
                        delattr(m, 'disable_weight_quant')
                    if hasattr(m, 'init_state'):
                        m.init_state.fill_(0)
                    # 如果此前注入过权重噪声，可在此关闭： m.inject_weight_noise = False
                else:
                    # 正式量化阶段
                    if hasattr(m, 'disable_weight_quant'):
                        delattr(m, 'disable_weight_quant')
                    # m.inject_weight_noise = False
            # ActLSQ: 激活量化控制 & 噪声 & offset 学习
            if isinstance(m, quant_layers.ActLSQ):
                if self.current_epoch < self.warmup_epochs:
                    # Warmup 期：跳过真实量化，但注入噪声
                    setattr(m, 'disable_act_quant', True)
                    # 保持 inject_act_noise = True（在 __init__ 已设置）
                    # offset 学习保持 False
                    m.learn_offset = False
                    # reset calibration state，以便 Warmup 结束后重新校准 alpha
                    m.init_state.fill_(0)
                    m.running_sum.zero_(); m.running_sqsum.zero_(); m.running_count.zero_()
                elif self.current_epoch == self.warmup_epochs:
                    # 刚结束 Warmup：启用真实量化 & 开始学习 offset
                    if hasattr(m, 'disable_act_quant'):
                        delattr(m, 'disable_act_quant')
                    # 关闭噪声注入
                    m.inject_act_noise = False
                    # 开启 offset 学习：offset 从 0 学习，也可在此动态初始化 offset 初始值
                    m.learn_offset = True
                    # 重置 calibration，以便 LSQ+ 初始化 alpha
                    m.init_state.fill_(0)
                    m.running_sum.zero_(); m.running_sqsum.zero_(); m.running_count.zero_()
                else:
                    # 正式量化阶段：保持量化 & offset 学习
                    if hasattr(m, 'disable_act_quant'):
                        delattr(m, 'disable_act_quant')
                    m.inject_act_noise = False
                    m.learn_offset = True

        for batch, (lr, hr, _) in enumerate(self.loader_train):
            lr, hr = self.prepare(lr, hr)
            timer_data.hold()
            timer_model.tic()

            self.optimizer.zero_grad()

            # forward: Warmup 期跳过真实量化但注入噪声，正式阶段启用量化并学习 offset
            sr = self.model(lr, 0)
            loss = self.loss(sr, hr)

            # 如需对 offset 或 alpha 加正则，可在此处加入正则项。例如对 offset 或 alpha 的 L2 正则
            # if self.args.offset_reg > 0: ...
            loss.backward()

            if self.args.gclip > 0:
                utils.clip_grad_value_(
                    self.model.parameters(),
                    self.args.gclip
                )

            self.optimizer.step()
            timer_model.hold()

            if (batch + 1) % self.args.print_every == 0:
                self.ckp.write_log('[{}/{}]\t{}\t{:.1f}+{:.1f}s'.format(
                    (batch + 1) * self.args.batch_size,
                    len(self.loader_train.dataset),
                    self.loss.display_loss(batch),
                    timer_model.release(),
                    timer_data.release()))

            timer_data.tic()

        self.loss.end_log(len(self.loader_train))
        self.error_last = self.loss.log[-1, -1]
        self.optimizer.schedule()

        # epoch 结束，current_epoch 自增
        self.current_epoch += 1

    def test(self):
        torch.set_grad_enabled(False)

        epoch = self.optimizer.get_last_epoch()
        self.ckp.write_log('\nEvaluation:')
        self.ckp.add_log(
            torch.zeros(1, len(self.loader_test), len(self.scale))
        )
        self.model.eval()
        self.ssim_log = torch.zeros(1, len(self.loader_test), len(self.scale))

        timer_test = utility.timer()
        if self.args.save_results: self.ckp.begin_background()

        with torch.no_grad():
            for idx_data, d in enumerate(self.loader_test):
                for idx_scale, scale in enumerate(self.scale):
                    d.dataset.set_scale(idx_scale)
                    for lr, hr, filename in tqdm(d, ncols=80):
                        lr, hr = self.prepare(lr, hr)
                        sr = self.model(lr, idx_scale)
                        sr = utility.quantize(sr, self.args.rgb_range)

                        save_list = [sr]
                        self.ckp.log[-1, idx_data, idx_scale] += utility.calc_psnr(
                            sr, hr, scale, self.args.rgb_range, dataset=d
                        )
                        self.ssim_log[0, idx_data, idx_scale] += utility.calc_ssim(
                            sr, hr, scale, dataset=d
                        )

                        if self.args.save_gt:
                            save_list.extend([lr, hr])

                        if self.args.save_results:
                            self.ckp.save_results(d, filename[0], save_list, scale)

                    self.ckp.log[-1, idx_data, idx_scale] /= len(d)
                    best = self.ckp.log.max(0)
                    self.ckp.write_log(
                        '[{} x{}]\tPSNR: {:.3f} (Best: {:.3f} @epoch {})'.format(
                            d.dataset.name,
                            scale,
                            self.ckp.log[-1, idx_data, idx_scale],
                            best[0][idx_data, idx_scale],
                            best[1][idx_data, idx_scale] + 1
                        )
                    )
                    self.ssim_log[0, idx_data, idx_scale] /= len(d)
                    self.ckp.write_log(
                        '[{} x{}]\tSSIM: {:.4f}'.format(
                            d.dataset.name,
                            scale,
                            self.ssim_log[0, idx_data, idx_scale]
                        )
                    )

        self.ckp.write_log('Forward: {:.2f}s\n'.format(timer_test.toc()))
        self.ckp.write_log('Saving...')

        if self.args.save_results:
            self.ckp.end_background()

        if not self.args.test_only:
            # 只在 warmup 结束后考虑保存最佳
            current_psnr = self.ckp.log[-1, 0, 0].item()
            if epoch > self.warmup_epochs:
                if current_psnr > self.best_psnr_after_warmup:
                    is_best = True
                    self.best_psnr_after_warmup = current_psnr
                else:
                    is_best = False
            else:
                is_best = False
            self.ckp.save(self, epoch, is_best=is_best)

        self.ckp.write_log(
            'Total: {:.2f}s\n'.format(timer_test.toc()), refresh=True
        )

        torch.set_grad_enabled(True)

    def prepare(self, *args):
        if self.args.cpu:
            device = torch.device('cpu')
        else:
            if torch.backends.mps.is_available():
                device = torch.device('mps')
            elif torch.cuda.is_available():
                device = torch.device('cuda')
            else:
                device = torch.device('cpu')
        def _prepare(tensor):
            if self.args.precision == 'half': tensor = tensor.half()
            return tensor.to(device)

        return [_prepare(a) for a in args]

    def terminate(self):
        if self.args.test_only:
            self.test()
            return True
        else:
            epoch = self.optimizer.get_last_epoch() + 1
            return epoch >= self.args.epochs

    def _get_device(self):
        if self.args.cpu:
            return torch.device('cpu')
        if torch.backends.mps.is_available():
            return torch.device('mps')
        if torch.cuda.is_available():
            return torch.device('cuda')
        return torch.device('cpu')
