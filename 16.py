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

    if args.data_test == ['video']:
        from videotester import VideoTester
        model = model_module.Model(args, checkpoint)
        t = VideoTester(args, model, checkpoint)
        t.test()
    else:
        if checkpoint.ok:
            loader = data.Data(args)
            # 构建模型
            _model = model_module.Model(args, checkpoint)

            # --- 注册量化检查 hooks ---
            hook_handles = []
            printed_conv_layers = set()
            printed_act_layers = set()

            def conv_forward_hook(module, inputs, output):
                # module: Conv2dLSQ 或 LinearLSQ
                w = module.weight.data
                if getattr(module, 'alpha', None) is not None:
                    alpha = module.alpha.detach()
                    Qn, Qp = module.Qn, module.Qp
                    w_q = (w / alpha).round().clamp(Qn, Qp) * alpha
                    if module not in printed_conv_layers:
                        print(f"[Quant Check] {module.__class__.__name__} ({module}):")
                        print(f"  weight before quant: min={w.min():.4f}, max={w.max():.4f}, mean={w.mean():.4f}")
                        print(f"  weight after quant:  min={w_q.min():.4f}, max={w_q.max():.4f}, mean={w_q.mean():.4f}")
                        printed_conv_layers.add(module)
                else:
                    if module not in printed_conv_layers:
                        print(f"[Quant Check] {module.__class__.__name__} ({module}) in fake mode (alpha=None).")
                        printed_conv_layers.add(module)

            def act_forward_hook(module, inputs, output):
                # module: ActLSQ
                x = inputs[0].detach()
                x_q = output.detach()
                if module not in printed_act_layers:
                    print(f"[Quant Check] {module.__class__.__name__} ({module}):")
                    print(f"  activation before quant: min={x.min():.4f}, max={x.max():.4f}, mean={x.mean():.4f}")
                    print(f"  activation after quant:  min={x_q.min():.4f}, max={x_q.max():.4f}, mean={x_q.mean():.4f}")
                    diff = (x - x_q)
                    print(f"  diff stats: mean={diff.mean():.4f}, std={diff.std():.4f}")
                    printed_act_layers.add(module)

            for name, m in _model.model.named_modules():
                if isinstance(m, quant_layers.Conv2dLSQ) or isinstance(m, quant_layers.LinearLSQ):
                    handle = m.register_forward_hook(conv_forward_hook)
                    hook_handles.append(handle)
                elif isinstance(m, quant_layers.ActLSQ):
                    handle = m.register_forward_hook(act_forward_hook)
                    hook_handles.append(handle)
            # --- 注册 hooks 完成 ---

            # 打印 QuantConv 配置（可选）
            print(">>> 验证所有 QuantConv 的 groups 和 shuffle 行为")
            for name, m in _model.model.named_modules():
                if isinstance(m, QuantConv):
                    g = m.conv_q.groups
                    out_ch = m.conv_q.out_channels
                    print(f"{name}: groups = {g}, out_ch//group_ch = {out_ch}//{out_ch//g} = {g}")

            # 构造 Trainer（loss 在 test_only 模式下为 None）
            _loss = loss.Loss(args, checkpoint) if not args.test_only else None
            t = Trainer(args, loader, _model, _loss, checkpoint)

            # 在训练或测试前做一次前向检查，避免 loader.loader_train 为 None
            if not args.test_only and getattr(loader, 'loader_train', None) is not None:
                try:
                    data_iter = iter(loader.loader_train)
                    lr_sample, hr_sample, _ = next(data_iter)
                    lr_sample, hr_sample = t.prepare(lr_sample, hr_sample)
                    # 根据需要选择 train() 模式或 eval() 模式
                    _model.model.eval()
                    with torch.no_grad():
                        _ = _model.model(lr_sample, 0)
                    print("[Quant Check] 训练模式下，已用训练集 sample 完成一次前向，打印了量化统计")
                except Exception:
                    pass
            elif args.test_only and getattr(loader, 'loader_test', None):
                # loader.loader_test 通常是列表或可迭代多个 DataLoader，选择第一个测试集
                try:
                    test_loaders = loader.loader_test
                    # 取第一个 DataLoader
                    first_loader = test_loaders[0] if isinstance(test_loaders, (list, tuple)) else test_loaders
                    data_iter = iter(first_loader)
                    lr_sample, hr_sample, _ = next(data_iter)
                    lr_sample, hr_sample = t.prepare(lr_sample, hr_sample)
                    _model.model.eval()
                    with torch.no_grad():
                        _ = _model.model(lr_sample, 0)
                    print("[Quant Check] test_only 模式下，已用测试集 sample 完成一次前向，打印了量化统计")
                except Exception:
                    pass
            else:
                print("[Quant Check] 未执行前向检查，可能 loader_train/loader_test 不可用或被跳过")

            # 训练/测试循环
            while not t.terminate():
                t.train()
                t.test()

            # 移除 hooks（如有需要）
            for handle in hook_handles:
                handle.remove()

            checkpoint.done()

if __name__ == '__main__':
    main()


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



import math
from enum import Enum

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function, Variable
from torch.nn.parameter import Parameter

# from mmpretrain.registry import MODELS
from scipy.stats import kstest
import pandas as pd

cnt = 0

act_init_mode = 'lsq+'
conv_init_mode = 'lsq+'
linear_init_mode = 'lsq+'



class Qmodes(Enum):
    layer_wise = 1
    kernel_wise = 2


def grad_scale(x, scale):
    y = x
    y_grad = x * scale
    return y.detach() - y_grad.detach() + y_grad


def get_sparsity_mask(param, sparsity):
    bottomk, _ = torch.topk(param.abs().view(-1), int(sparsity * param.numel()), largest=False, sorted=True)
    threshold = bottomk.data[-1]  # This is the largest element from the group of elements that we prune away
    return torch.gt(torch.abs(param), threshold).type(param.type())


def round_pass(x):
    y = x.round()
    y_grad = x
    return y.detach() - y_grad.detach() + y_grad


class FunStopGradient(torch.autograd.Function):

    @staticmethod
    def forward(ctx, weight, stopGradientMask):
        ctx.save_for_backward(stopGradientMask)
        return weight

    @staticmethod
    def backward(ctx, grad_outputs):
        stopGradientMask, = ctx.saved_tensors
        grad_inputs = grad_outputs * stopGradientMask
        return grad_inputs, None


def log_shift(value_fp):
    value_shift = 2 ** (torch.log2(value_fp).ceil())
    return value_shift


def clamp(input, min, max, inplace=False):
    if inplace:
        input.clamp_(min, max)
        return input
    return torch.clamp(input, min, max)


def get_quantized_range(num_bits, signed=True):
    if signed:
        n = 2 ** (num_bits - 1)
        return -n, n - 1
    return 0, 2 ** num_bits - 1


def linear_quantize(input, scale_factor, inplace=False):
    if inplace:
        input.mul_(scale_factor).round_()
        return input
    return torch.round(scale_factor * input)


def linear_quantize_clamp(input, scale_factor, clamp_min, clamp_max, inplace=False):
    output = linear_quantize(input, scale_factor, inplace)
    return clamp(output, clamp_min, clamp_max, inplace)


def linear_dequantize(input, scale_factor, inplace=False):
    if inplace:
        input.div_(scale_factor)
        return input
    return input / scale_factor


def truncation(fp_data, nbits=8):
    il = torch.log2(torch.max(fp_data.max(), fp_data.min().abs())) + 1
    il = math.ceil(il - 1e-5)
    qcode = nbits - il
    scale_factor = 2 ** qcode
    clamp_min, clamp_max = get_quantized_range(nbits, signed=True)
    q_data = linear_quantize_clamp(fp_data, scale_factor, clamp_min, clamp_max)
    q_data = linear_dequantize(q_data, scale_factor)
    return q_data, qcode


def get_default_kwargs_q(kwargs_q, layer_type):
    default = {
        'nbits': 4
    }
    if isinstance(layer_type, _Conv2dQ):
        default.update({
            'mode': Qmodes.kernel_wise})
        # 'mode': Qmodes.kernel_wise})
    elif isinstance(layer_type, _LinearQ):
        pass
    elif isinstance(layer_type, _ActQ):
        pass
        # default.update({
        #     'signed': 'Auto'})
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
        self.nbits = kwargs_q['nbits']
        if self.nbits < 0:
            self.register_parameter('alpha', None)
            return
        self.q_mode = kwargs_q['mode']
        if self.q_mode == Qmodes.kernel_wise:
            self.alpha = Parameter(torch.Tensor(out_channels).view(out_channels, 1, 1, 1))
        else:  # layer-wise quantization
            self.alpha = Parameter(torch.Tensor(1))
        self.register_buffer('init_state', torch.zeros(1))

    def add_param(self, param_k, param_v):
        self.kwargs_q[param_k] = param_v

    def set_bit(self, nbits):
        self.kwargs_q['nbits'] = nbits

    def extra_repr(self):
        s_prefix = super(_Conv2dQ, self).extra_repr()
        if self.alpha is None:
            return '{}, fake'.format(s_prefix)
        return '{}, {}'.format(s_prefix, self.kwargs_q)


class _LinearQ(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, **kwargs_q):
        super(_LinearQ, self).__init__(in_features=in_features, out_features=out_features, bias=bias)
        self.kwargs_q = get_default_kwargs_q(kwargs_q, layer_type=self)
        self.nbits = kwargs_q['nbits']
        if self.nbits < 0:
            self.register_parameter('alpha', None)
            return
        self.alpha = Parameter(torch.Tensor(1))
        self.register_buffer('init_state', torch.zeros(1))

    def add_param(self, param_k, param_v):
        self.kwargs_q[param_k] = param_v

    def extra_repr(self):
        s_prefix = super(_LinearQ, self).extra_repr()
        if self.alpha is None:
            return '{}, fake'.format(s_prefix)
        return '{}, {}'.format(s_prefix, self.kwargs_q)


class _ActQ(nn.Module):
    def __init__(self, **kwargs_q):
        super(_ActQ, self).__init__()
        self.kwargs_q = get_default_kwargs_q(kwargs_q, layer_type=self)
        self.nbits = kwargs_q['nbits']
        if self.nbits < 0:
            self.register_parameter('alpha', None)
            return
        # 不在这里直接创建 alpha，而是在 forward 时根据通道数动态创建
        self.register_buffer('init_state', torch.zeros(1))
        # 不使用 signed buffer 统一管理签名，per-channel 时在 forward 处理
        # self.register_buffer('signed', torch.zeros(1))

    def add_param(self, param_k, param_v):
        self.kwargs_q[param_k] = param_v

    def set_bit(self, nbits):
        self.kwargs_q['nbits'] = nbits

    def extra_repr(self):
        if not hasattr(self, 'alpha') or self.alpha is None:
            return 'fake'
        return '{}'.format(self.kwargs_q)


### Learned Step size Quantization
class FunLSQ(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, alpha, g, Qn, Qp):
        assert alpha > 0, 'alpha = {}'.format(alpha)
        ctx.save_for_backward(weight, alpha)
        ctx.other = g, Qn, Qp
        q_w = (weight / alpha).round().clamp(Qn, Qp)
        w_q = q_w * alpha
        return w_q

    @staticmethod
    def backward(ctx, grad_weight):
        weight, alpha = ctx.saved_tensors
        g, Qn, Qp = ctx.other
        q_w = weight / alpha
        indicate_small = (q_w < Qn).float()
        indicate_big = (q_w > Qp).float()
        # indicate_middle = torch.ones(indicate_small.shape).to(indicate_small.device) - indicate_small - indicate_big
        indicate_middle = 1.0 - indicate_small - indicate_big  # Thanks to @haolibai
        grad_alpha = ((indicate_small * Qn + indicate_big * Qp + indicate_middle * (
                -q_w + q_w.round())) * grad_weight * g).sum().unsqueeze(dim=0)
        grad_weight = indicate_middle * grad_weight
        # The following operation can make sure that alpha is always greater than zero in any case and can also
        # suppress the update speed of alpha. (Personal understanding)
        # grad_alpha.clamp_(-alpha.item(), alpha.item())  # FYI
        return grad_weight, grad_alpha, None, None, None


def grad_scale(x, scale):
    y = x
    y_grad = x * scale
    return y.detach() - y_grad.detach() + y_grad


def round_pass(x):
    y = x.round()
    y_grad = x
    return y.detach() - y_grad.detach() + y_grad


class ActLSQ(_ActQ):
    def __init__(self, nbits_a=4, **kwargs):
        super(ActLSQ, self).__init__(nbits=nbits_a)
        # 这里提前初始化属性，避免 later getattr 失败
        self.Qn = None
        self.Qp = None
        # nbits 存在于 self.nbits
        # 不在 __init__ 中创建 alpha，forward 时根据输入通道数动态创建
        # self.alpha = None

    def forward(self, x):
        # 首次初始化：动态创建 per-channel alpha
        if self.training and self.init_state == 0:
            # x shape: [N, C, H, W]
            N, C, H, W = x.shape
            # 创建 alpha 参数，形状 [1, C, 1, 1]
            alpha = Parameter(torch.zeros(1, C, 1, 1, device=x.device, dtype=x.dtype))
            # 计算 per-channel mean 和 std
            mean = x.mean(dim=[0, 2, 3])  # [C]
            var = x.var(dim=[0, 2, 3], unbiased=False)  # [C]
            std = torch.sqrt(var + 1e-6)
            # LSQ+ 初始化：alpha_c = max(mean - 3*std, mean + 3*std) / (2^{nbits-1})
            alpha_init = (mean.abs() + 3 * std) / (2 ** (self.nbits - 1))
            #alpha_init = torch.max(mean - 3 * std, mean + 3 * std) / (2 ** (self.nbits - 1))  # [C]
            alpha.data.copy_(alpha_init.view(1, C, 1, 1))
            # 注册 parameter
            self.register_parameter('alpha', alpha)
            self.init_state.fill_(1)

        # 若 alpha 不存在或为 None，直接返回 x
        if not hasattr(self, 'alpha') or self.alpha is None:
            # 清除 Qn/Qp，以免残留
            self.Qn = None
            self.Qp = None
            return x

        # 计算 per-channel Qn, Qp，并保存到实例属性
        # 先判断每通道是否含负：reshape 再 min
        x_reshaped = x.view(x.shape[0], x.shape[1], -1)  # [N, C, H*W]
        min_per_channel = x_reshaped.min(dim=2)[0].min(dim=0)[0]  # [C]
        signed_mask = (min_per_channel < -1e-5)  # BoolTensor [C]
        # 统一 Qp magnitude：nbits 相同
        Qp_val = 2 ** (self.nbits - 1) - 1
        Qn_signed_val = -2 ** (self.nbits - 1)
        # 构造 tensor 形状 [1, C, 1, 1]
        Qp_tensor = torch.full((1, x.shape[1], 1, 1), Qp_val, device=x.device, dtype=x.dtype)
        Qn_tensor = torch.where(
            signed_mask.view(1, x.shape[1], 1, 1),
            torch.full((1, x.shape[1], 1, 1), Qn_signed_val, device=x.device, dtype=x.dtype),
            torch.zeros((1, x.shape[1], 1, 1), device=x.device, dtype=x.dtype)
        )
        # 保存到实例，供外部 hook 使用
        self.Qn = Qn_tensor
        self.Qp = Qp_tensor

        # 梯度缩放 g：按通道统一 g（也可改为 per-channel，但这里保持统一）
        N_per = x.shape[0] * x.shape[2] * x.shape[3]
        g = 1.0 / math.sqrt(N_per * Qp_val)

        # 量化流程
        alpha = grad_scale(self.alpha, g)  # [1,C,1,1]
        x_div = (x / alpha).clamp(self.Qn, self.Qp)
        x_q = round_pass(x_div) * alpha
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

        self.Qn = -2 ** (self.nbits - 1)
        self.Qp = 2 ** (self.nbits - 1) - 1

    def forward(self, x):
        # quant act
        if self.quant_act is not None:
            x = self.quant_act(x)

        if self.alpha is None:
            return F.conv2d(x, self.weight, self.bias, self.stride,
                            self.padding, self.dilation, self.groups)
        # w_reshape = self.weight.reshape([self.weight.shape[0], -1]).transpose(0, 1)

        if self.training and self.init_state == 0:  # init conv
            if conv_init_mode == 'lsq':
                self.alpha.data.copy_(2 * self.weight.abs().mean() / math.sqrt(self.Qp))  # LSQ official init
            elif conv_init_mode == 'max':
                self.alpha.data.copy_(self.weight.abs().max() / 2 ** (self.nbits - 1))
            elif conv_init_mode == 'lsq+':
                mean = self.weight.mean()
                std = torch.sqrt(self.weight.var())
                self.alpha.data.copy_(torch.max(mean - 3 * std, mean + 3 * std) / 2 ** (self.nbits - 1))  # LSQ+
            else:
                raise Exception("Unknown scale init mode")
            # self.alpha.data.copy_(self.weight.abs().max() * 2)
            self.init_state.fill_(1)

            '''data = self.weight
            max_ = data.max()
            min_ = data.min()
            mean_ = data.mean()
            var_ = data.var()
            std_ = torch.sqrt(var_)
            sig1 = ((data >= -1 * std_) * (data <= 1 * std_)).sum() / data.numel()
            sig3 = ((data >= -3 * std_) * (data <= 3 * std_)).sum() / data.numel()
            sigq = ((data >= -self.alpha.data.item() * math.sqrt(self.Qp)) * (
                    data <= self.alpha.data.item() * math.sqrt(self.Qp))).sum() / data.numel()'''
            # df = pd.DataFrame(data.numpy().reshape(-1), columns=['value'])
            # p = kstest(df, 'norm', (df['value'].cpu().mean(), df['value'].std()))[1]
            # print('CONV\t alpha:%6.5f min:%6.5f max:%6.5f mean:%6.5f std:%6.5f;  sig1:%6.5f sig3:%6.5f sigq:%6.5f' % (
            #     self.alpha.data, min_, max_, mean_, std_, sig1, sig3, sigq,))
        """  
        Implementation according to paper. 
        Feels wrong ...
        When we initialize the alpha as a big number (e.g., self.weight.abs().max() * 2), 
        the clamp function can be skipped.
        Then we get w_q = w / alpha * alpha = w, and $\frac{\partial w_q}{\partial \alpha} = 0$
        As a result, I don't think the pseudo-code in the paper echoes the formula.

        Please see jupyter/STE_LSQ.ipynb fo detailed comparison.
        """
        g = 1.0 / math.sqrt(self.weight.numel() * self.Qp)

        # Method1: 31GB GPU memory (AlexNet w4a4 bs 2048) 17min/epoch
        alpha = grad_scale(self.alpha, g)
        w_q = round_pass((self.weight / alpha).clamp(self.Qn, self.Qp)) * alpha
        # w_q = self.weight

        # w = w.clamp(Qn, Qp)
        # q_w = round_pass(w)
        # w_q = q_w * alpha

        # Method2: 25GB GPU memory (AlexNet w4a4 bs 2048) 32min/epoch
        # w_q = FunLSQ.apply(self.weight, self.alpha, g, Qn, Qp)
        # wq = y.transpose(0, 1).reshape(self.weight.shape).detach() + self.weight - self.weight.detach()
        # return F.conv2d(x, w_q, self.bias, self.stride,
        #                 self.padding, self.dilation, self.groups)

        # if w_q.size(1) == 3:    # stem
        #     t = F.conv2d(x, w_q, None, self.stride, self.padding, self.dilation, self.groups) / alpha / self.quant_act.alpha
        # elif w_q.size(1) == 1:   # DConv
        #     t = F.conv2d(x, w_q, None, self.stride, self.padding, self.dilation, self.groups) / alpha / self.quant_act.alpha
        # else:   # PConv
        #     t = None
        #     chans = w_q.size(1)
        #     for i in range(chans // 16):
        #         if i == 0:
        #             t = F.conv2d(x[:, :16, :, :], w_q[:, :16, ...], None, self.stride, self.padding, self.dilation, self.groups) / alpha / self.quant_act.alpha
        #         else:
        #             t = torch.cat((t, F.conv2d(x[:, i*16:(i+1)*16, :, :], w_q[:, i*16:(i+1)*16, ...], None, self.stride, self.padding, self.dilation, self.groups) / alpha / self.quant_act.alpha), dim=1)

        # # print(x / self.quant_act.alpha, w_q / alpha, self.bias, t)
        # if not hasattr(self, 'cnt'):
        #     global cnt
        #     self.cnt = cnt
        #     self.res_list = t
        #     cnt += 1
        # else:
        #     self.res_list = torch.cat((self.res_list, t), dim=0)

        # print(self.cnt, self.res_list.shape)
        # if self.res_list.shape[0] > 1000 and (not hasattr(self, 'visit')):
        #     self.visit = True
        #     print("Got!")
        #     import numpy as np
        #     np.save("feature_maps/mobileone_4w4a_%d.npy" % self.cnt, self.res_list.cpu().numpy())

        return F.conv2d(x, w_q, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)

    def forward_fp32(self, x):
        return F.conv2d(x, self.weight, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)

    def forward_fuse(self, x, weight, bias):
        # quant act
        if self.quant_act is not None:
            x = self.quant_act(x)

        if self.alpha is None:
            return F.conv2d(x, weight, bias, self.stride,
                            self.padding, self.dilation, self.groups)
        Qn = -2 ** (self.nbits - 1)
        Qp = 2 ** (self.nbits - 1) - 1
        if self.training and self.init_state == 0:
            self.alpha.data.copy_(2 * weight.abs().mean() / math.sqrt(Qp))  # LSQ official init
            # self.alpha.data.copy_(self.weight.abs().max() / 2 ** (self.nbits - 1))
            # self.alpha.data.copy_(self.weight.abs().max() * 2)
            self.init_state.fill_(1)

        g = 1.0 / math.sqrt(weight.numel() * Qp)

        # Method1: 31GB GPU memory (AlexNet w4a4 bs 2048) 17min/epoch
        alpha = grad_scale(self.alpha, g)
        w_q = round_pass((weight / alpha).clamp(Qn, Qp)) * alpha

        return F.conv2d(x, w_q, bias, self.stride,
                        self.padding, self.dilation, self.groups)

    # def forward_fuse(self, x, weight, bias):
    #     # quant act
    #     if self.quant_act is not None:
    #         x = self.quant_act(x)

    #     if self.alpha is None:
    #         return F.conv2d(x, weight, bias, self.stride,
    #                         self.padding, self.dilation, self.groups)

    #     if self.training and self.init_state == 0:    # init conv
    #         if conv_init_mode == 'lsq':
    #             self.alpha.data.copy_(2 * weight.abs().mean() / math.sqrt(self.Qp))    # LSQ official init
    #         else:
    #             raise Exception("Unknown scale init mode")
    #         # self.alpha.data.copy_(self.weight.abs().max() * 2)
    #         self.init_state.fill_(1)

    #     g = 1.0 / math.sqrt(weight.numel() * self.Qp)

    #     # Method1: 31GB GPU memory (AlexNet w4a4 bs 2048) 17min/epoch
    #     alpha = grad_scale(self.alpha, g)
    #     w_q = round_pass((weight / alpha).clamp(self.Qn, self.Qp)) * alpha
    #     return F.conv2d(x, w_q, bias, self.stride,
    #                     self.padding, self.dilation, self.groups)


class LinearLSQ(_LinearQ):
    def __init__(self, in_features, out_features, bias=True, nbits_w=4, nbits_a=4, **kwargs):
        super(LinearLSQ, self).__init__(in_features=in_features,
                                        out_features=out_features, bias=bias, nbits=nbits_w)
        self.quant_act = ActLSQ(nbits_a)

        self.Qn = -2 ** (self.nbits - 1)
        self.Qp = 2 ** (self.nbits - 1) - 1

    def forward(self, x):
        # quant act
        x = self.quant_act(x)

        if self.alpha is None:
            return F.linear(x, self.weight, self.bias)
        if self.training and self.init_state == 0:  # init linear
            if linear_init_mode == 'lsq':
                self.alpha.data.copy_(2 * self.weight.abs().mean() / math.sqrt(self.Qp))  # LSQ official init
            elif linear_init_mode == 'max':
                self.alpha.data.copy_(self.weight.abs().max() / 2 ** (self.nbits - 1))
            elif linear_init_mode == 'lsq+':
                mean = self.weight.mean()
                std = torch.sqrt(self.weight.var())
                self.alpha.data.copy_(torch.max(mean - 3 * std, mean + 3 * std) / 2 ** (self.nbits - 1))  # LSQ+
            else:
                raise Exception("Unknown scale init mode")
            self.init_state.fill_(1)
        g = 1.0 / math.sqrt(self.weight.numel() * self.Qp)

        # Method1:
        alpha = grad_scale(self.alpha, g)
        w_q = round_pass((self.weight / alpha).clamp(self.Qn, self.Qp)) * alpha
        # w_q = self.weight

        # w = self.weight / alpha
        # w = w.clamp(Qn, Qp)
        # q_w = round_pass(w)
        # w_q = q_w * alpha

        # Method2:
        # w_q = FunLSQ.apply(self.weight, self.alpha, g, Qn, Qp)
        return F.linear(x, w_q, self.bias)
    
    
    
原始的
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



import math
from enum import Enum

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function, Variable
from torch.nn.parameter import Parameter

# from mmpretrain.registry import MODELS
from scipy.stats import kstest
import pandas as pd

cnt = 0

act_init_mode = 'lsq'
conv_init_mode = 'lsq'
linear_init_mode = 'lsq'



class Qmodes(Enum):
    layer_wise = 1
    kernel_wise = 2


def grad_scale(x, scale):
    y = x
    y_grad = x * scale
    return y.detach() - y_grad.detach() + y_grad


def get_sparsity_mask(param, sparsity):
    bottomk, _ = torch.topk(param.abs().view(-1), int(sparsity * param.numel()), largest=False, sorted=True)
    threshold = bottomk.data[-1]  # This is the largest element from the group of elements that we prune away
    return torch.gt(torch.abs(param), threshold).type(param.type())


def round_pass(x):
    y = x.round()
    y_grad = x
    return y.detach() - y_grad.detach() + y_grad


class FunStopGradient(torch.autograd.Function):

    @staticmethod
    def forward(ctx, weight, stopGradientMask):
        ctx.save_for_backward(stopGradientMask)
        return weight

    @staticmethod
    def backward(ctx, grad_outputs):
        stopGradientMask, = ctx.saved_tensors
        grad_inputs = grad_outputs * stopGradientMask
        return grad_inputs, None


def log_shift(value_fp):
    value_shift = 2 ** (torch.log2(value_fp).ceil())
    return value_shift


def clamp(input, min, max, inplace=False):
    if inplace:
        input.clamp_(min, max)
        return input
    return torch.clamp(input, min, max)


def get_quantized_range(num_bits, signed=True):
    if signed:
        n = 2 ** (num_bits - 1)
        return -n, n - 1
    return 0, 2 ** num_bits - 1


def linear_quantize(input, scale_factor, inplace=False):
    if inplace:
        input.mul_(scale_factor).round_()
        return input
    return torch.round(scale_factor * input)


def linear_quantize_clamp(input, scale_factor, clamp_min, clamp_max, inplace=False):
    output = linear_quantize(input, scale_factor, inplace)
    return clamp(output, clamp_min, clamp_max, inplace)


def linear_dequantize(input, scale_factor, inplace=False):
    if inplace:
        input.div_(scale_factor)
        return input
    return input / scale_factor


def truncation(fp_data, nbits=8):
    il = torch.log2(torch.max(fp_data.max(), fp_data.min().abs())) + 1
    il = math.ceil(il - 1e-5)
    qcode = nbits - il
    scale_factor = 2 ** qcode
    clamp_min, clamp_max = get_quantized_range(nbits, signed=True)
    q_data = linear_quantize_clamp(fp_data, scale_factor, clamp_min, clamp_max)
    q_data = linear_dequantize(q_data, scale_factor)
    return q_data, qcode


def get_default_kwargs_q(kwargs_q, layer_type):
    default = {
        'nbits': 4
    }
    if isinstance(layer_type, _Conv2dQ):
        default.update({
            'mode': Qmodes.kernel_wise})
        # 'mode': Qmodes.kernel_wise})
    elif isinstance(layer_type, _LinearQ):
        pass
    elif isinstance(layer_type, _ActQ):
        pass
        # default.update({
        #     'signed': 'Auto'})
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
        self.nbits = kwargs_q['nbits']
        if self.nbits < 0:
            self.register_parameter('alpha', None)
            return
        self.q_mode = kwargs_q['mode']
        if self.q_mode == Qmodes.kernel_wise:
            self.alpha = Parameter(torch.Tensor(out_channels).view(out_channels, 1, 1, 1))
        else:  # layer-wise quantization
            self.alpha = Parameter(torch.Tensor(1))
        self.register_buffer('init_state', torch.zeros(1))

    def add_param(self, param_k, param_v):
        self.kwargs_q[param_k] = param_v

    def set_bit(self, nbits):
        self.kwargs_q['nbits'] = nbits

    def extra_repr(self):
        s_prefix = super(_Conv2dQ, self).extra_repr()
        if self.alpha is None:
            return '{}, fake'.format(s_prefix)
        return '{}, {}'.format(s_prefix, self.kwargs_q)


class _LinearQ(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, **kwargs_q):
        super(_LinearQ, self).__init__(in_features=in_features, out_features=out_features, bias=bias)
        self.kwargs_q = get_default_kwargs_q(kwargs_q, layer_type=self)
        self.nbits = kwargs_q['nbits']
        if self.nbits < 0:
            self.register_parameter('alpha', None)
            return
        self.alpha = Parameter(torch.Tensor(1))
        self.register_buffer('init_state', torch.zeros(1))

    def add_param(self, param_k, param_v):
        self.kwargs_q[param_k] = param_v

    def extra_repr(self):
        s_prefix = super(_LinearQ, self).extra_repr()
        if self.alpha is None:
            return '{}, fake'.format(s_prefix)
        return '{}, {}'.format(s_prefix, self.kwargs_q)


class _ActQ(nn.Module):
    def __init__(self, **kwargs_q):
        super(_ActQ, self).__init__()
        self.kwargs_q = get_default_kwargs_q(kwargs_q, layer_type=self)
        self.nbits = kwargs_q['nbits']
        if self.nbits < 0:
            self.register_parameter('alpha', None)
            return
        # self.signed = kwargs_q['signed']
        self.alpha = Parameter(torch.Tensor(1))
        self.register_buffer('init_state', torch.zeros(1))
        self.register_buffer('signed', torch.zeros(1))

    def add_param(self, param_k, param_v):
        self.kwargs_q[param_k] = param_v

    def set_bit(self, nbits):
        self.kwargs_q['nbits'] = nbits

    def extra_repr(self):
        # s_prefix = super(_ActQ, self).extra_repr()
        if self.alpha is None:
            return 'fake'
        return '{}'.format(self.kwargs_q)


### Learned Step size Quantization
class FunLSQ(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, alpha, g, Qn, Qp):
        assert alpha > 0, 'alpha = {}'.format(alpha)
        ctx.save_for_backward(weight, alpha)
        ctx.other = g, Qn, Qp
        q_w = (weight / alpha).round().clamp(Qn, Qp)
        w_q = q_w * alpha
        return w_q

    @staticmethod
    def backward(ctx, grad_weight):
        weight, alpha = ctx.saved_tensors
        g, Qn, Qp = ctx.other
        q_w = weight / alpha
        indicate_small = (q_w < Qn).float()
        indicate_big = (q_w > Qp).float()
        # indicate_middle = torch.ones(indicate_small.shape).to(indicate_small.device) - indicate_small - indicate_big
        indicate_middle = 1.0 - indicate_small - indicate_big  # Thanks to @haolibai
        grad_alpha = ((indicate_small * Qn + indicate_big * Qp + indicate_middle * (
                -q_w + q_w.round())) * grad_weight * g).sum().unsqueeze(dim=0)
        grad_weight = indicate_middle * grad_weight
        # The following operation can make sure that alpha is always greater than zero in any case and can also
        # suppress the update speed of alpha. (Personal understanding)
        # grad_alpha.clamp_(-alpha.item(), alpha.item())  # FYI
        return grad_weight, grad_alpha, None, None, None


def grad_scale(x, scale):
    y = x
    y_grad = x * scale
    return y.detach() - y_grad.detach() + y_grad


def round_pass(x):
    y = x.round()
    y_grad = x
    return y.detach() - y_grad.detach() + y_grad


class ActLSQ(_ActQ):
    def __init__(self, nbits_a=4, **kwargs):
        super(ActLSQ, self).__init__(nbits=nbits_a)

    def forward(self, x):
        if self.alpha is None:
            return x

        if self.training and self.init_state == 0:  # init: act
            # The init alpha for activation is very very important as the experimental results shows.
            # Please select a init_rate for activation.
            # self.alpha.data.copy_(x.max() / 2 ** (self.nbits - 1) * self.init_rate)
            if x.min() < -1e-5:
                self.signed.data.fill_(1)
            if self.signed == 1:
                self.Qn = -2 ** (self.nbits - 1)
                self.Qp = 2 ** (self.nbits - 1) - 1
            else:
                self.Qn = 0
                self.Qp = 2 ** self.nbits - 1
            if act_init_mode == 'lsq':
                self.alpha.data.copy_(2 * x.abs().mean() / math.sqrt(self.Qp))  # LSQ official init
            elif act_init_mode == 'max':
                self.alpha.data.copy_(x.abs().max() / 2 ** (self.nbits - 1))
            elif act_init_mode == 'lsq+':
                mean = x.mean()
                std = torch.sqrt(x.var())
                self.alpha.data.copy_(torch.max(mean - 3 * std, mean + 3 * std) / 2 ** (self.nbits - 1))  # LSQ+
            else:
                raise Exception("Unknown scale init mode")
            self.init_state.fill_(1)

            data = x.reshape(-1)
            max_ = data.max()
            min_ = data.min()
            mean_ = data.mean()
            var_ = data.var()
            std_ = torch.sqrt(var_)
            sig1 = ((data >= -1 * std_) * (data <= 1 * std_)).sum() / data.numel()
            sig3 = ((data >= -3 * std_) * (data <= 3 * std_)).sum() / data.numel()
            sigq = ((data >= -self.alpha.data.item() * math.sqrt(self.Qp)) * (
                    data <= self.alpha.data.item() * math.sqrt(self.Qp))).sum() / data.numel()
            # df = pd.DataFrame(data.cpu().numpy().reshape(-1), columns=['value'])
            # p = kstest(df, 'norm', (df['value'].mean(), df['value'].std()))[1]
            # print('ACT\t alpha:%6.5f min:%6.5f max:%6.5f mean:%6.5f std:%6.5f;  sig1:%6.5f sig3:%6.5f sigq:%6.5f' % (
            #     self.alpha.data, min_, max_, mean_, std_, sig1, sig3, sigq))

        if not hasattr(self, "Qp"):
            if x.min() < -1e-5:
                self.signed.data.fill_(1)
            if self.signed == 1:
                self.Qn = -2 ** (self.nbits - 1)
                self.Qp = 2 ** (self.nbits - 1) - 1
            else:
                self.Qn = 0
                self.Qp = 2 ** self.nbits - 1

        g = 1.0 / math.sqrt(x.numel() * self.Qp)

        # Method1:
        alpha = grad_scale(self.alpha, g)
        x = round_pass((x / alpha).clamp(self.Qn, self.Qp)) * alpha

        # x = x / alpha
        # x = x.clamp(Qn, Qp)
        # q_x = round_pass(x)
        # x_q = q_x * alpha

        # Method2:
        # x_q = FunLSQ.apply(x, self.alpha, g, Qn, Qp)
        return x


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

        self.Qn = -2 ** (self.nbits - 1)
        self.Qp = 2 ** (self.nbits - 1) - 1

    def forward(self, x):
        # quant act
        if self.quant_act is not None:
            x = self.quant_act(x)

        if self.alpha is None:
            return F.conv2d(x, self.weight, self.bias, self.stride,
                            self.padding, self.dilation, self.groups)
        # w_reshape = self.weight.reshape([self.weight.shape[0], -1]).transpose(0, 1)

        if self.training and self.init_state == 0:  # init conv
            if conv_init_mode == 'lsq':
                self.alpha.data.copy_(2 * self.weight.abs().mean() / math.sqrt(self.Qp))  # LSQ official init
            elif conv_init_mode == 'max':
                self.alpha.data.copy_(self.weight.abs().max() / 2 ** (self.nbits - 1))
            elif conv_init_mode == 'lsq+':
                mean = self.weight.mean()
                std = torch.sqrt(self.weight.var())
                self.alpha.data.copy_(torch.max(mean - 3 * std, mean + 3 * std) / 2 ** (self.nbits - 1))  # LSQ+
            else:
                raise Exception("Unknown scale init mode")
            # self.alpha.data.copy_(self.weight.abs().max() * 2)
            self.init_state.fill_(1)

            '''data = self.weight
            max_ = data.max()
            min_ = data.min()
            mean_ = data.mean()
            var_ = data.var()
            std_ = torch.sqrt(var_)
            sig1 = ((data >= -1 * std_) * (data <= 1 * std_)).sum() / data.numel()
            sig3 = ((data >= -3 * std_) * (data <= 3 * std_)).sum() / data.numel()
            sigq = ((data >= -self.alpha.data.item() * math.sqrt(self.Qp)) * (
                    data <= self.alpha.data.item() * math.sqrt(self.Qp))).sum() / data.numel()'''
            # df = pd.DataFrame(data.numpy().reshape(-1), columns=['value'])
            # p = kstest(df, 'norm', (df['value'].cpu().mean(), df['value'].std()))[1]
            # print('CONV\t alpha:%6.5f min:%6.5f max:%6.5f mean:%6.5f std:%6.5f;  sig1:%6.5f sig3:%6.5f sigq:%6.5f' % (
            #     self.alpha.data, min_, max_, mean_, std_, sig1, sig3, sigq,))
        """  
        Implementation according to paper. 
        Feels wrong ...
        When we initialize the alpha as a big number (e.g., self.weight.abs().max() * 2), 
        the clamp function can be skipped.
        Then we get w_q = w / alpha * alpha = w, and $\frac{\partial w_q}{\partial \alpha} = 0$
        As a result, I don't think the pseudo-code in the paper echoes the formula.

        Please see jupyter/STE_LSQ.ipynb fo detailed comparison.
        """
        g = 1.0 / math.sqrt(self.weight.numel() * self.Qp)

        # Method1: 31GB GPU memory (AlexNet w4a4 bs 2048) 17min/epoch
        alpha = grad_scale(self.alpha, g)
        w_q = round_pass((self.weight / alpha).clamp(self.Qn, self.Qp)) * alpha
        # w_q = self.weight

        # w = w.clamp(Qn, Qp)
        # q_w = round_pass(w)
        # w_q = q_w * alpha

        # Method2: 25GB GPU memory (AlexNet w4a4 bs 2048) 32min/epoch
        # w_q = FunLSQ.apply(self.weight, self.alpha, g, Qn, Qp)
        # wq = y.transpose(0, 1).reshape(self.weight.shape).detach() + self.weight - self.weight.detach()
        # return F.conv2d(x, w_q, self.bias, self.stride,
        #                 self.padding, self.dilation, self.groups)

        # if w_q.size(1) == 3:    # stem
        #     t = F.conv2d(x, w_q, None, self.stride, self.padding, self.dilation, self.groups) / alpha / self.quant_act.alpha
        # elif w_q.size(1) == 1:   # DConv
        #     t = F.conv2d(x, w_q, None, self.stride, self.padding, self.dilation, self.groups) / alpha / self.quant_act.alpha
        # else:   # PConv
        #     t = None
        #     chans = w_q.size(1)
        #     for i in range(chans // 16):
        #         if i == 0:
        #             t = F.conv2d(x[:, :16, :, :], w_q[:, :16, ...], None, self.stride, self.padding, self.dilation, self.groups) / alpha / self.quant_act.alpha
        #         else:
        #             t = torch.cat((t, F.conv2d(x[:, i*16:(i+1)*16, :, :], w_q[:, i*16:(i+1)*16, ...], None, self.stride, self.padding, self.dilation, self.groups) / alpha / self.quant_act.alpha), dim=1)

        # # print(x / self.quant_act.alpha, w_q / alpha, self.bias, t)
        # if not hasattr(self, 'cnt'):
        #     global cnt
        #     self.cnt = cnt
        #     self.res_list = t
        #     cnt += 1
        # else:
        #     self.res_list = torch.cat((self.res_list, t), dim=0)

        # print(self.cnt, self.res_list.shape)
        # if self.res_list.shape[0] > 1000 and (not hasattr(self, 'visit')):
        #     self.visit = True
        #     print("Got!")
        #     import numpy as np
        #     np.save("feature_maps/mobileone_4w4a_%d.npy" % self.cnt, self.res_list.cpu().numpy())

        return F.conv2d(x, w_q, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)

    def forward_fp32(self, x):
        return F.conv2d(x, self.weight, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)

    def forward_fuse(self, x, weight, bias):
        # quant act
        if self.quant_act is not None:
            x = self.quant_act(x)

        if self.alpha is None:
            return F.conv2d(x, weight, bias, self.stride,
                            self.padding, self.dilation, self.groups)
        Qn = -2 ** (self.nbits - 1)
        Qp = 2 ** (self.nbits - 1) - 1
        if self.training and self.init_state == 0:
            self.alpha.data.copy_(2 * weight.abs().mean() / math.sqrt(Qp))  # LSQ official init
            # self.alpha.data.copy_(self.weight.abs().max() / 2 ** (self.nbits - 1))
            # self.alpha.data.copy_(self.weight.abs().max() * 2)
            self.init_state.fill_(1)

        g = 1.0 / math.sqrt(weight.numel() * Qp)

        # Method1: 31GB GPU memory (AlexNet w4a4 bs 2048) 17min/epoch
        alpha = grad_scale(self.alpha, g)
        w_q = round_pass((weight / alpha).clamp(Qn, Qp)) * alpha

        return F.conv2d(x, w_q, bias, self.stride,
                        self.padding, self.dilation, self.groups)

    # def forward_fuse(self, x, weight, bias):
    #     # quant act
    #     if self.quant_act is not None:
    #         x = self.quant_act(x)

    #     if self.alpha is None:
    #         return F.conv2d(x, weight, bias, self.stride,
    #                         self.padding, self.dilation, self.groups)

    #     if self.training and self.init_state == 0:    # init conv
    #         if conv_init_mode == 'lsq':
    #             self.alpha.data.copy_(2 * weight.abs().mean() / math.sqrt(self.Qp))    # LSQ official init
    #         else:
    #             raise Exception("Unknown scale init mode")
    #         # self.alpha.data.copy_(self.weight.abs().max() * 2)
    #         self.init_state.fill_(1)

    #     g = 1.0 / math.sqrt(weight.numel() * self.Qp)

    #     # Method1: 31GB GPU memory (AlexNet w4a4 bs 2048) 17min/epoch
    #     alpha = grad_scale(self.alpha, g)
    #     w_q = round_pass((weight / alpha).clamp(self.Qn, self.Qp)) * alpha
    #     return F.conv2d(x, w_q, bias, self.stride,
    #                     self.padding, self.dilation, self.groups)


class LinearLSQ(_LinearQ):
    def __init__(self, in_features, out_features, bias=True, nbits_w=4, nbits_a=4, **kwargs):
        super(LinearLSQ, self).__init__(in_features=in_features,
                                        out_features=out_features, bias=bias, nbits=nbits_w)
        self.quant_act = ActLSQ(nbits_a)

        self.Qn = -2 ** (self.nbits - 1)
        self.Qp = 2 ** (self.nbits - 1) - 1

    def forward(self, x):
        # quant act
        x = self.quant_act(x)

        if self.alpha is None:
            return F.linear(x, self.weight, self.bias)
        if self.training and self.init_state == 0:  # init linear
            if linear_init_mode == 'lsq':
                self.alpha.data.copy_(2 * self.weight.abs().mean() / math.sqrt(self.Qp))  # LSQ official init
            elif linear_init_mode == 'max':
                self.alpha.data.copy_(self.weight.abs().max() / 2 ** (self.nbits - 1))
            elif linear_init_mode == 'lsq+':
                mean = self.weight.mean()
                std = torch.sqrt(self.weight.var())
                self.alpha.data.copy_(torch.max(mean - 3 * std, mean + 3 * std) / 2 ** (self.nbits - 1))  # LSQ+
            else:
                raise Exception("Unknown scale init mode")
            self.init_state.fill_(1)
        g = 1.0 / math.sqrt(self.weight.numel() * self.Qp)

        # Method1:
        alpha = grad_scale(self.alpha, g)
        w_q = round_pass((self.weight / alpha).clamp(self.Qn, self.Qp)) * alpha
        # w_q = self.weight

        # w = self.weight / alpha
        # w = w.clamp(Qn, Qp)
        # q_w = round_pass(w)
        # w_q = q_w * alpha

        # Method2:
        # w_q = FunLSQ.apply(self.weight, self.alpha, g, Qn, Qp)
        return F.linear(x, w_q, self.bias)








#edsr_quant.py
# edsr_quant.py
from model import common
import torch.nn as nn
import torch
from model.quant_layers import Conv2dLSQ, ActLSQ, Qmodes
#from models import channel_shuffle  # 如果你没有这个函数，可直接复制上面定义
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

        # 分组数：每 group_channels 个输出通道一组
        groups = out_ch // group_channels
        # groups 至少为 1，并且 in_ch 能被 groups 整除，否则退回到普通卷积
        if groups < 1 or in_ch < groups or (in_ch % groups != 0):
            groups = 1

        self.conv_q = Conv2dLSQ(
            in_ch, out_ch, ksize,
            stride=stride, padding=padding,
            groups=groups, bias=bias,
            nbits_w=nbits_w, nbits_a=nbits_a
        )
        self.conv_q.q_mode = Qmodes.kernel_wise


    def forward(self, x):
        # 激活量化
        x = self.conv_q.quant_act(x)
        # 权重量化后的卷积
        x = self.conv_q(x)
        # channel shuffle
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
        
        # 用量化 conv 代替 default_conv
        conv = lambda in_c, out_c, k, bias=True: QuantConv(
            in_c, out_c, k, bias=bias,
            group_channels=16,  # 每 16 通道一组
            nbits_w=4, nbits_a=4
        )

        # 均值搬移层不用动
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
                act=nn.Identity(),  # 激活我们用 ActLSQ，放到内部 QuantConv 里
                res_scale=args.res_scale
            ))
        # body 最后一层再一层量化卷积
        body.append(conv(n_feats, n_feats, kernel_size, bias=True))
        self.body = nn.Sequential(*body)

        # tail：上采样 + 量化 conv
        m_tail = []
        # Upsampler 保持不变，只把 conv 换成 QuantConv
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
