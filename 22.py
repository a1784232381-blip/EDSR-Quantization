# warmup 加 批次采集

#trainer.py 
import os
import math
from decimal import Decimal

import utility  # 你的项目中已有的 utility 模块
import torch
import torch.nn.utils as utils
from tqdm import tqdm

# 导入量化相关模块
import model.quant_layers as quant_layers

class Trainer():
    def __init__(self, args, loader, my_model, my_loss, ckp):
        self.args = args
        self.scale = args.scale

        self.ckp = ckp
        self.loader_train = loader.loader_train
        self.loader_test = loader.loader_test
        self.model = my_model
        self.loss = my_loss
        self.optimizer = utility.make_optimizer(args, self.model)

        if self.args.load != '':
            self.optimizer.load(ckp.dir, epoch=len(ckp.log))

        self.error_last = 1e8

        # ===== 新增 warmup/校准 相关 =====
        self.warmup_epochs = getattr(self.args, 'warmup_epochs', 0)
        self.act_calib_batches = getattr(self.args, 'act_calib_batches', 0)
        self.best_psnr_after_warmup = float('-inf')
        # 量化后最佳结果记录
        self.best_psnr_quant = float('-inf')
        self.best_epoch_quant = None
        # 初始化关闭量化
        quant_layers.QUANT = False

    def train(self):
        epoch = self.optimizer.get_last_epoch() + 1

        # ===== 进入训练前，根据 epoch 处理校准和量化开关 =====
        # 若刚过完 warmup，进行 act 校准
        if epoch == self.warmup_epochs + 1 and self.act_calib_batches > 0:
            self.ckp.write_log(f'=== Act calibration: {self.act_calib_batches} batches ===')
            # 重置所有量化层 init_state，以便重新初始化 alpha
            for m in self.model.modules():
                if hasattr(m, 'init_state'):
                    m.init_state.fill_(0)
            # 保持 QUANT=False，只触发初始化 alpha
            quant_layers.QUANT = False
            self.model.train()
            cnt = 0
            for batch, (lr, hr, *_) in enumerate(self.loader_train):
                if cnt >= self.act_calib_batches:
                    break
                lr, hr = self.prepare(lr, hr)
                with torch.no_grad():
                    _ = self.model(lr, 0)  # 假设 scale_idx 0，用于触发初始化
                cnt += 1
            self.ckp.write_log('=== Act calibration done ===')

        # 根据是否仍在 warmup 阶段，打开或关闭量化
        if epoch <= self.warmup_epochs:
            quant_layers.QUANT = False
        else:
            quant_layers.QUANT = True

        # 正式开始训练
        self.loss.step()
        lr = self.optimizer.get_lr()
        self.ckp.write_log('[Epoch {}]\tLearning rate: {:.2e}'.format(epoch, Decimal(lr)))
        self.loss.start_log()
        self.model.train()

        timer_data, timer_model = utility.timer(), utility.timer()
        self.loader_train.dataset.set_scale(0)
        for batch, (lr, hr, *_) in enumerate(self.loader_train):
            lr, hr = self.prepare(lr, hr)
            timer_data.hold()
            timer_model.tic()

            self.optimizer.zero_grad()
            sr = self.model(lr, 0)
            loss = self.loss(sr, hr)
            loss.backward()
            if self.args.gclip > 0:
                utils.clip_grad_value_(self.model.parameters(), self.args.gclip)
            self.optimizer.step()

            timer_model.hold()

            if (batch + 1) % self.args.print_every == 0:
                self.ckp.write_log('[{}/{}]\t{}\t{:.1f}+{:.1f}s'.format(
                    (batch + 1) * self.args.batch_size,
                    len(self.loader_train.dataset),
                    self.loss.display_loss(batch),
                    timer_model.release(), timer_data.release()
                ))

            timer_data.tic()

        self.loss.end_log(len(self.loader_train))
        self.error_last = self.loss.log[-1, -1]
        self.optimizer.schedule()

    def test(self):
        torch.set_grad_enabled(False)

        epoch = self.optimizer.get_last_epoch()
        self.ckp.write_log('\nEvaluation:')
        self.ckp.add_log(torch.zeros(1, len(self.loader_test), len(self.scale)))
        self.model.eval()
        self.ssim_log = torch.zeros(1, len(self.loader_test), len(self.scale))

        timer_test = utility.timer()
        if self.args.save_results:
            self.ckp.begin_background()

        # 判断当前是否处于量化评估阶段（epoch > warmup_epochs）
        is_quant_eval = (epoch > self.warmup_epochs)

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
                    self.ckp.write_log('[{} x{}]\tPSNR: {:.3f} (Best: {:.3f} @epoch {})'.format(
                        d.dataset.name, scale,
                        self.ckp.log[-1, idx_data, idx_scale],
                        best[0][idx_data, idx_scale], best[1][idx_data, idx_scale] + 1
                    ))
                    self.ssim_log[0, idx_data, idx_scale] /= len(d)
                    self.ckp.write_log('[{} x{}]\tSSIM: {:.4f}'.format(
                        d.dataset.name, scale, self.ssim_log[0, idx_data, idx_scale]
                    ))

        self.ckp.write_log('Forward: {:.2f}s\n'.format(timer_test.toc()))
        self.ckp.write_log('Saving...')

        if self.args.save_results:
            self.ckp.end_background()

        if not self.args.test_only:
            # 计算当前 PSNR，并在量化评估阶段更新最佳量化结果
            current_psnr = self.ckp.log[-1, 0, 0].item()
            if is_quant_eval:
                # 如果比已有 best_psnr_quant 更好，更新并记录 epoch
                if current_psnr > self.best_psnr_quant:
                    self.best_psnr_quant = current_psnr
                    self.best_epoch_quant = epoch
                    # 在终端输出新的量化最佳记录
                    self.ckp.write_log(f'>>> New best quantized PSNR: {current_psnr:.3f} @epoch {epoch}')
                else:
                    # 输出当前量化 PSNR 与历史最佳对比
                    self.ckp.write_log(f'>>> Current quantized PSNR: {current_psnr:.3f}; Best quantized PSNR: {self.best_psnr_quant:.3f} @epoch {self.best_epoch_quant}')
            # 保存 model_latest，每 epoch 保存；若在量化阶段且优于 warmup 之后的最佳，则替换 model_best
            if epoch > self.warmup_epochs:
                is_best = (current_psnr > self.best_psnr_after_warmup)
                if is_best:
                    self.best_psnr_after_warmup = current_psnr
                self.ckp.save(self, epoch, is_best=is_best)
            else:
                # warmup 阶段不更新 model_best，但依旧保存 model_latest
                self.ckp.save(self, epoch, is_best=False)

        self.ckp.write_log('Total: {:.2f}s\n'.format(timer_test.toc()), refresh=True)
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
            if self.args.precision == 'half':
                tensor = tensor.half()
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


#edsr_quant.py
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
        x = self.conv_q(x)  # Conv2dLSQ.forward 内部已调用 quant_act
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

    def forward(self, x, scale_idx=None):
        x = self.sub_mean(x)
        x = self.head(x)

        res = self.body(x)
        res = res + x

        x = self.tail(res)
        x = self.add_mean(x)
        return x

#quant_layers.py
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

# 全局量化开关，Trainer 中切换
QUANT = True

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
    threshold = bottomk.data[-1]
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
        indicate_middle = 1.0 - indicate_small - indicate_big
        grad_alpha = ((indicate_small * Qn + indicate_big * Qp + indicate_middle * (
                -q_w + q_w.round())) * grad_weight * g).sum().unsqueeze(dim=0)
        grad_weight = indicate_middle * grad_weight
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
        self.Qn = None
        self.Qp = None

    def forward(self, x):
        # 首次初始化：动态创建 per-channel alpha
        if self.training and self.init_state == 0:
            N, C, H, W = x.shape
            alpha = Parameter(torch.zeros(1, C, 1, 1, device=x.device, dtype=x.dtype))
            mean = x.mean(dim=[0, 2, 3])
            var = x.var(dim=[0, 2, 3], unbiased=False)
            std = torch.sqrt(var + 1e-6)
            alpha_init = (mean.abs() + 3 * std) / (2 ** (self.nbits - 1))
            alpha.data.copy_(alpha_init.view(1, C, 1, 1))
            self.register_parameter('alpha', alpha)
            self.init_state.fill_(1)

        # 若 alpha 不存在或为 None，或全局未开启量化，返回 x
        if not hasattr(self, 'alpha') or self.alpha is None or not QUANT:
            return x

        # 原有量化流程（用 alpha 计算 x_q）
        x_reshaped = x.view(x.shape[0], x.shape[1], -1)
        min_per_channel = x_reshaped.min(dim=2)[0].min(dim=0)[0]
        signed_mask = (min_per_channel < -1e-5)
        Qp_val = 2 ** (self.nbits - 1) - 1
        Qn_signed_val = -2 ** (self.nbits - 1)
        Qp_tensor = torch.full((1, x.shape[1], 1, 1), Qp_val, device=x.device, dtype=x.dtype)
        Qn_tensor = torch.where(
            signed_mask.view(1, x.shape[1], 1, 1),
            torch.full((1, x.shape[1], 1, 1), Qn_signed_val, device=x.device, dtype=x.dtype),
            torch.zeros((1, x.shape[1], 1, 1), device=x.device, dtype=x.dtype)
        )
        self.Qn = Qn_tensor
        self.Qp = Qp_tensor

        N_per = x.shape[0] * x.shape[2] * x.shape[3]
        g = 1.0 / math.sqrt(N_per * Qp_val)
        alpha = grad_scale(self.alpha, g)
        x_div = (x / alpha).clamp(self.Qn, self.Qp)
        x_q = round_pass(x_div) * alpha

        # ===== 在此插入调试打印 =====
       
        # 通过 alpha 参数计算 step = self.alpha 或 grad-scale 后的 alpha?
            # 这里使用 self.alpha 代表量化步长
        #step = self.alpha.detach()
            # 计算整数化表示
        #Qn = -2 ** (self.nbits - 1)
        #Qp = 2 ** (self.nbits - 1) - 1
            # 以第一通道、小批量示例打印前5个元素
            # 先规范到与 x 形状一致的 q_x_int:
            # note: x_div 已 clamp 和 round_pass，但 round_pass 有 gradient hack
        #q_x_int = torch.clamp(torch.round(x / step), Qn, Qp)
        #print(f"[ActLSQ调试] step = {step.view(-1)[0].item():.6f}")  # 仅打印第一个通道 step
        #flat = q_x_int.view(-1)
        #print(f"[ActLSQ调试] q_x_int[0:5] = {flat[:5].cpu().detach()}")
        #print(f"[ActLSQ调试] 原始x范围: min={x.min().item():.4f}, max={x.max().item():.4f}")
        #print(f"[ActLSQ调试] 最大量化误差: {(x - x_q).abs().max().item():.6f}")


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
        # activation 量化或仅初始化 alpha（ActLSQ 内会检查 QUANT）
        if self.quant_act is not None:
            x = self.quant_act(x)

        if self.alpha is None:
            return F.conv2d(x, self.weight, self.bias, self.stride,
                            self.padding, self.dilation, self.groups)

        # 初始化 alpha
        if self.training and self.init_state == 0:
            if conv_init_mode == 'lsq':
                self.alpha.data.copy_(2 * self.weight.abs().mean() / math.sqrt(self.Qp))
            elif conv_init_mode == 'max':
                self.alpha.data.copy_(self.weight.abs().max() / 2 ** (self.nbits - 1))
            elif conv_init_mode == 'lsq+':
                mean = self.weight.mean()
                std = torch.sqrt(self.weight.var())
                self.alpha.data.copy_(torch.max(mean - 3 * std, mean + 3 * std) / 2 ** (self.nbits - 1))
            else:
                raise Exception("Unknown scale init mode")
            self.init_state.fill_(1)

        # 根据全局 QUANT 决定是否量化
        if not QUANT:
            return F.conv2d(x, self.weight, self.bias, self.stride,
                            self.padding, self.dilation, self.groups)

        # 量化逻辑
        g = 1.0 / math.sqrt(self.weight.numel() * self.Qp)
        alpha = grad_scale(self.alpha, g)
        w_q = round_pass((self.weight / alpha).clamp(self.Qn, self.Qp)) * alpha

        # 权重量化检查：比较原 weight 与 w_q 差异
        '''try:
            w = self.weight.data
            diff = (w - w_q).abs().mean().item()
            print(f"[Conv2dLSQ量化] 层 {self}: weight vs w_q 平均差 = {diff:.6f}")
        except Exception:
            pass'''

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
            self.alpha.data.copy_(2 * weight.abs().mean() / math.sqrt(Qp))
            self.init_state.fill_(1)

        # 根据全局 QUANT 决定是否量化
        if not QUANT:
            return F.conv2d(x, weight, bias, self.stride,
                            self.padding, self.dilation, self.groups)

        g = 1.0 / math.sqrt(weight.numel() * Qp)
        alpha = grad_scale(self.alpha, g)
        w_q = round_pass((weight / alpha).clamp(Qn, Qp)) * alpha

        # 权重量化检查（fuse 版）
        try:
            diff = (weight - w_q).abs().mean().item()
            print(f"[Conv2dLSQ.forward_fuse 量化] 层 {self}: weight vs w_q 平均差 = {diff:.6f}")
        except Exception:
            pass

        return F.conv2d(x, w_q, bias, self.stride,
                        self.padding, self.dilation, self.groups)

class LinearLSQ(_LinearQ):
    def __init__(self, in_features, out_features, bias=True, nbits_w=4, nbits_a=4, **kwargs):
        super(LinearLSQ, self).__init__(in_features=in_features,
                                        out_features=out_features, bias=bias, nbits=nbits_w)
        self.quant_act = ActLSQ(nbits_a)

        self.Qn = -2 ** (self.nbits - 1)
        self.Qp = 2 ** (self.nbits - 1) - 1

    def forward(self, x):
        # activation 量化或仅初始化 alpha
        x = self.quant_act(x)

        if self.alpha is None:
            return F.linear(x, self.weight, self.bias)
        # 初始化 alpha
        if self.training and self.init_state == 0:
            if linear_init_mode == 'lsq':
                self.alpha.data.copy_(2 * self.weight.abs().mean() / math.sqrt(self.Qp))
            elif linear_init_mode == 'max':
                self.alpha.data.copy_(self.weight.abs().max() / 2 ** (self.nbits - 1))
            elif linear_init_mode == 'lsq+':
                mean = self.weight.mean()
                std = torch.sqrt(self.weight.var())
                self.alpha.data.copy_(torch.max(mean - 3 * std, mean + 3 * std) / 2 ** (self.nbits - 1))
            else:
                raise Exception("Unknown scale init mode")
            self.init_state.fill_(1)

        # 根据全局 QUANT 决定是否量化
        if not QUANT:
            return F.linear(x, self.weight, self.bias)

        # 量化逻辑
        g = 1.0 / math.sqrt(self.weight.numel() * self.Qp)
        alpha = grad_scale(self.alpha, g)
        w_q = round_pass((self.weight / alpha).clamp(self.Qn, self.Qp)) * alpha

        # 权重量化检查（LinearLSQ）
        try:
            diff = (self.weight.data - w_q).abs().mean().item()
            print(f"[LinearLSQ量化] 层 {self}: weight vs w_q 平均差 = {diff:.6f}")
        except Exception:
            pass

        return F.linear(x, w_q, self.bias)
