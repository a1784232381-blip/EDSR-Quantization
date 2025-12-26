# quant_layers.py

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
        # 初始化 alpha 避免未赋值随机值
        with torch.no_grad():
            self.alpha.data.zero_()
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
        with torch.no_grad():
            self.alpha.data.zero_()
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
        with torch.no_grad():
            self.alpha.data.zero_()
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
            alpha_det = self.alpha.detach()
            noise = (torch.rand_like(x) - 0.5) * alpha_det * self.act_noise_scale
            x = x + noise

        # 量化带 offset
        g = 1.0 / math.sqrt(x.numel() * self.Qp)
        alpha = grad_scale(self.alpha, g)
        if self.learn_offset:
            offset = grad_scale(self.offset, g)
        else:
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
                 padding=1, dilation=1, groups=1, bias=True, nbits_w=4, nbits_a=4, quant_act=True, **kwargs):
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
                # 若 alpha 未初始化，可能为零，此时噪声幅度低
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
        if self.training and int(self.init_state.item()) == 0:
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
        if self.training and int(self.init_state.item()) == 0:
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
        if self.training and int(self.init_state.item()) == 0:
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
