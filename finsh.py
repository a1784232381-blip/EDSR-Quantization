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

    # 可在此处根据 args 设置量化模块全局参数
    # 例如：
    import model.quant_layers as _ql
    _ql.act_calib_batches = args.act_calib_batches
    _ql.conv_init_mode = 'lsq+'
    _ql.act_init_mode = 'lsq+'
    _ql.linear_init_mode = 'lsq+'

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
                    # 展示 offset 信息
                    if hasattr(module, 'offset'):
                        off = module.offset.detach()
                        try:
                            print(f"  offset: {off.item():.4f}, learn_offset={getattr(module, 'learn_offset', False)}")
                        except:
                            print(f"  offset tensor: {off}, learn_offset={getattr(module, 'learn_offset', False)}")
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

            # 构造 Trainer，**不再传入 warmup_epochs 参数**
            _loss = loss.Loss(args, checkpoint) if not args.test_only else None
            t = Trainer(args, loader, _model, _loss, checkpoint)

            # 在训练或测试前做一次前向检查，避免 loader.loader_train 为 None
            if not args.test_only and getattr(loader, 'loader_train', None) is not None:
                try:
                    data_iter = iter(loader.loader_train)
                    lr_sample, hr_sample, _ = next(data_iter)
                    lr_sample, hr_sample = t.prepare(lr_sample, hr_sample)
                    _model.model.eval()
                    with torch.no_grad():
                        _ = _model.model(lr_sample, 0)
                    print("[Quant Check] 训练模式下，已用训练集 sample 完成一次前向，打印了量化及 offset 统计")
                except Exception:
                    pass
            elif args.test_only and getattr(loader, 'loader_test', None):
                try:
                    test_loaders = loader.loader_test
                    first_loader = test_loaders[0] if isinstance(test_loaders, (list, tuple)) else test_loaders
                    data_iter = iter(first_loader)
                    lr_sample, hr_sample, _ = next(data_iter)
                    lr_sample, hr_sample = t.prepare(lr_sample, hr_sample)
                    _model.model.eval()
                    with torch.no_grad():
                        _ = _model.model(lr_sample, 0)
                    print("[Quant Check] test_only 模式下，已用测试集 sample 完成一次前向，打印了量化及 offset 统计")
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

        # 将命令行的 act_calib_batches 传给 quant_layers
        quant_layers.act_calib_batches = getattr(self.args, 'act_calib_batches', quant_layers.act_calib_batches)

        if self.args.load != '':
            # 如果恢复优化器状态
            self.optimizer.load(ckp.dir, epoch=len(ckp.log))

        self.error_last = 1e8
        # 记录 warmup 结束后最佳量化阶段 PSNR
        self.best_post_warmup = float('-inf')
        self.best_post_warmup_epoch = 0

    def train(self):
        self.loss.step()
        epoch = self.optimizer.get_last_epoch() + 1
        lr = self.optimizer.get_lr()

        self.ckp.write_log(
            '[Epoch {}]\tLearning rate: {:.2e}'.format(epoch, Decimal(lr))
        )
        self.loss.start_log()
        self.model.train()

        # === 1. 根据 epoch 控制 warmup & 噪声 & weight-quant & activation-quant ===
        if epoch <= self.args.warmup_epochs:
            for m in self.model.model.modules():
                if isinstance(m, quant_layers.Conv2dLSQ) or isinstance(m, quant_layers.LinearLSQ):
                    setattr(m, 'disable_weight_quant', True)
                    if hasattr(m, 'quant_act') and m.quant_act is not None:
                        setattr(m.quant_act, 'disable_act_quant', True)
                        m.quant_act.inject_act_noise = (self.args.act_noise_scale > 0)
                        m.quant_act.act_noise_scale = self.args.act_noise_scale
                    m.inject_weight_noise = (self.args.weight_noise_scale > 0)
                    m.weight_noise_scale = self.args.weight_noise_scale
                elif isinstance(m, quant_layers.ActLSQ):
                    setattr(m, 'disable_act_quant', True)
                    m.inject_act_noise = (self.args.act_noise_scale > 0)
                    m.act_noise_scale = self.args.act_noise_scale
        else:
            # 超过 warmup：解除 disable_act_quant，确保 calibration 触发
            for m in self.model.model.modules():
                if isinstance(m, quant_layers.Conv2dLSQ) or isinstance(m, quant_layers.LinearLSQ):
                    setattr(m, 'disable_weight_quant', False)
                    m.inject_weight_noise = False
                    if hasattr(m, 'quant_act') and m.quant_act is not None:
                        setattr(m.quant_act, 'disable_act_quant', False)
                        m.quant_act.inject_act_noise = False
                elif isinstance(m, quant_layers.ActLSQ):
                    setattr(m, 'disable_act_quant', False)
                    m.inject_act_noise = False
            # 若需要噪声衰减，可保持 disable_act_quant=False，以保证量化阶段可注入噪声
            if self.args.noise_schedule_epochs is not None:
                rel_epoch = epoch - self.args.warmup_epochs
                total = self.args.noise_schedule_epochs
                if rel_epoch <= total:
                    factor = max(0.0, 1 - rel_epoch / total)
                    for m in self.model.model.modules():
                        if isinstance(m, quant_layers.Conv2dLSQ) or isinstance(m, quant_layers.LinearLSQ):
                            if hasattr(m, 'quant_act') and m.quant_act is not None:
                                setattr(m.quant_act, 'disable_act_quant', False)
                                m.quant_act.inject_act_noise = (self.args.act_noise_scale * factor > 0)
                                m.quant_act.act_noise_scale = self.args.act_noise_scale * factor
                            m.inject_weight_noise = (self.args.weight_noise_scale * factor > 0)
                            m.weight_noise_scale = self.args.weight_noise_scale * factor
                        elif isinstance(m, quant_layers.ActLSQ):
                            setattr(m, 'disable_act_quant', False)
                            m.inject_act_noise = (self.args.act_noise_scale * factor > 0)
                            m.act_noise_scale = self.args.act_noise_scale * factor
                else:
                    for m in self.model.model.modules():
                        if isinstance(m, quant_layers.Conv2dLSQ) or isinstance(m, quant_layers.LinearLSQ):
                            m.inject_weight_noise = False
                            if hasattr(m, 'quant_act') and m.quant_act is not None:
                                setattr(m.quant_act, 'disable_act_quant', False)
                                m.quant_act.inject_act_noise = False
                        elif isinstance(m, quant_layers.ActLSQ):
                            setattr(m, 'disable_act_quant', False)
                            m.inject_act_noise = False

        # === 2. 在 warmup 之后的第一 epoch，做 activation calibration 并保存 alpha_init, offset_init ===
        if epoch == self.args.warmup_epochs + 1:
            # 确保解除 disable_act_quant
            self.model.train()
            # Activation calibration
            with torch.no_grad():
                cnt = 0
                for data in self.loader_train:
                    lr, hr = data[0], data[1]
                    lr, hr = self.prepare(lr, hr)
                    _ = self.model(lr, 0)
                    cnt += 1
                    if cnt >= self.args.act_calib_batches:
                        break
            # 保存 alpha_init、开启 offset 学习
            for m in self.model.model.modules():
                if isinstance(m, quant_layers.ActLSQ) and getattr(m, 'alpha', None) is not None:
                    try:
                        m.alpha_init = m.alpha.detach().clone()
                    except:
                        m.alpha_init = None
                    if self.args.learn_offset:
                        m.learn_offset = True
                        try:
                            m.offset_init = m.offset.detach().clone()
                        except:
                            m.offset_init = None
            # Dummy forward for weight alpha 初始化
            with torch.no_grad():
                for data in self.loader_train:
                    lr, hr = data[0], data[1]
                    lr, hr = self.prepare(lr, hr)
                    # 一次 forward 会触发 Conv2dLSQ alpha 初始化
                    _ = self.model(lr, 0)
                    break

        # === 3. 正常训练循环 ===
        timer_data, timer_model = utility.timer(), utility.timer()
        self.loader_train.dataset.set_scale(0)
        for batch, data in enumerate(self.loader_train):
            lr, hr = data[0], data[1]
            lr, hr = self.prepare(lr, hr)
            timer_data.hold(); timer_model.tic()

            self.optimizer.zero_grad()
            sr = self.model(lr, 0)
            loss = self.loss(sr, hr)

            # === 4. 添加 alpha/offset 正则 ===
            if self.args.alpha_act_reg > 0:
                reg = 0.0
                for m in self.model.model.modules():
                    if isinstance(m, quant_layers.ActLSQ) and getattr(m, 'alpha', None) is not None and hasattr(m, 'alpha_init') and m.alpha_init is not None:
                        diff = m.alpha - m.alpha_init
                        reg = reg + torch.sum(diff * diff)
                loss = loss + self.args.alpha_act_reg * reg
            if self.args.offset_reg > 0:
                reg_o = 0.0
                for m in self.model.model.modules():
                    if isinstance(m, quant_layers.ActLSQ) and getattr(m, 'learn_offset', False) and hasattr(m, 'offset_init') and m.offset_init is not None:
                        diff_o = m.offset - m.offset_init
                        reg_o = reg_o + torch.sum(diff_o * diff_o)
                loss = loss + self.args.offset_reg * reg_o

            loss.backward()
            if self.args.gclip > 0:
                utils.clip_grad_value_(self.model.parameters(), self.args.gclip)
            self.optimizer.step()

            # === 5. 权重裁剪 ===
            if self.args.weight_clip_val is not None or self.args.weight_clip_norm is not None:
                for m in self.model.model.modules():
                    if isinstance(m, quant_layers.Conv2dLSQ) or isinstance(m, quant_layers.LinearLSQ):
                        if self.args.weight_clip_val is not None:
                            m.clip_weight(self.args.weight_clip_val)
                        if self.args.weight_clip_norm is not None:
                            m.clip_weight_norm(self.args.weight_clip_norm)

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
        if self.args.alpha_reg_decay and epoch > self.args.warmup_epochs:
            self.args.alpha_act_reg *= self.args.alpha_reg_decay_rate
        self.optimizer.schedule()

        # === 6. 打印 offset（若在量化阶段并且 learn_offset=True）===
        if epoch > self.args.warmup_epochs and self.args.learn_offset:
            offsets = []
            for name, m in self.model.model.named_modules():
                if isinstance(m, quant_layers.ActLSQ) and getattr(m, 'learn_offset', False):
                    val = m.offset.detach().cpu().numpy()
                    # 如果是标量，用 float，否则转列表
                    if hasattr(val, 'shape') and val.shape == ():
                        offsets.append((name, float(val)))
                    else:
                        offsets.append((name, val.tolist()))
            if offsets:
                msg = 'Offsets after epoch {}: '.format(epoch) + ', '.join(f'{n}={v}' for n, v in offsets)
                self.ckp.write_log(msg)

    def test(self):
        torch.set_grad_enabled(False)

        epoch = self.optimizer.get_last_epoch()
        self.ckp.write_log('\nEvaluation:')
        self.ckp.add_log(
            torch.zeros(1, len(self.loader_test), len(self.scale))
        )
        self.model.eval()

        timer_test = utility.timer()
        if self.args.save_results: self.ckp.begin_background()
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
                    if self.args.save_gt:
                        save_list.extend([lr, hr])

                    if self.args.save_results:
                        self.ckp.save_results(d, filename[0], save_list, scale)

                self.ckp.log[-1, idx_data, idx_scale] /= len(d)
                best = self.ckp.log.max(0)
                curr_psnr = self.ckp.log[-1, idx_data, idx_scale].item()
                prev_best_val = best[0][idx_data, idx_scale].item()
                prev_best_epoch = best[1][idx_data, idx_scale].item() + 1
                self.ckp.write_log(
                    '[{} x{}]\tPSNR: {:.3f} (Best: {:.3f} @epoch {})'.format(
                        d.dataset.name,
                        scale,
                        curr_psnr,
                        prev_best_val,
                        prev_best_epoch
                    )
                )

        self.ckp.write_log('Forward: {:.2f}s\n'.format(timer_test.toc()))
        self.ckp.write_log('Saving...')

        if self.args.save_results:
            self.ckp.end_background()

        if not self.args.test_only:
            current_avg = float(self.ckp.log[-1].mean().item())
            if epoch > self.args.warmup_epochs:
                if current_avg > self.best_post_warmup:
                    self.best_post_warmup = current_avg
                    self.best_post_warmup_epoch = epoch
                    is_best = True
                else:
                    is_best = False
                self.ckp.save(self, epoch, is_best=is_best)
                self.ckp.write_log(f'[Warmup后最佳量化 PSNR: {self.best_post_warmup:.3f} @epoch {self.best_post_warmup_epoch}]')
            else:
                self.ckp.save(self, epoch, is_best=False)
        else:
            # test_only 模式，加载并打印训练时保存的 best_post_warmup
            current_avg = float(self.ckp.log[-1].mean().item())
            self.ckp.write_log(f'[TestOnly] 当前模型平均 PSNR={current_avg:.3f}')
            if hasattr(self, 'best_post_warmup_epoch') and self.best_post_warmup_epoch > 0:
                self.ckp.write_log(f'[TestOnly] 训练阶段 warmup 后最佳量化 PSNR={self.best_post_warmup:.3f} @epoch {self.best_post_warmup_epoch}')
            else:
                self.ckp.write_log('[TestOnly] 无训练阶段最佳量化记录')

        # === 在测试时也打印 offset（若量化阶段并 learn_offset=True）===
        if epoch > self.args.warmup_epochs and self.args.learn_offset:
            offsets = []
            for name, m in self.model.model.named_modules():
                if isinstance(m, quant_layers.ActLSQ) and getattr(m, 'learn_offset', False):
                    val = m.offset.detach().cpu().numpy()
                    if hasattr(val, 'shape') and val.shape == ():
                        offsets.append((name, float(val)))
                    else:
                        offsets.append((name, val.tolist()))
            if offsets:
                msg = 'Offsets at test epoch {}: '.format(epoch) + ', '.join(f'{n}={v}' for n, v in offsets)
                self.ckp.write_log(msg)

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
                 padding=1, dilation=1, groups=1, bias=True, nbits_w=8, nbits_a=8, quant_act=True, **kwargs):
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
    
    
    
import argparse
import template

parser = argparse.ArgumentParser(description='EDSR and MDSR')

parser.add_argument('--debug', action='store_true',
                    help='Enables debug mode')
parser.add_argument('--template', default='.',
                    help='You can set various templates in option.py')

parser.add_argument('--learn_offset', action='store_true',
                    help='Enable learning offset in activation quantization')

parser.add_argument('--warmup_epochs', type=int, default=2,
                    help='Number of epochs for full-precision warmup before enabling quantization')
parser.add_argument('--act_calib_batches', type=int, default=800,
                    help='Number of batches per warmup epoch to collect activation stats for calibration')
parser.add_argument('--group_channels', type=int, default=16,
                    help='QuantConv 中每组通道数')
parser.add_argument('--nbits_w', type=int, default=4, help='权重量化位宽')
parser.add_argument('--nbits_a', type=int, default=4, help='激活量化位宽')

# Quantization noise injection parameters
parser.add_argument('--act_noise_scale', type=float, default=0.0,
                    help='Scale of activation noise to inject during warmup/quantization')
parser.add_argument('--weight_noise_scale', type=float, default=0.0,
                    help='Scale of weight noise to inject during warmup/quantization')
parser.add_argument('--noise_schedule_epochs', type=int, default=None,
                    help='Number of epochs after warmup over which noise scale decays to zero')

# Regularization for quantization parameters
parser.add_argument('--alpha_act_reg', type=float, default=0.0,
                    help='Regularization coefficient for activation alpha deviation from initial')
parser.add_argument('--alpha_reg_decay', action='store_true',
                    help='Enable decay of alpha regularization after warmup')
parser.add_argument('--alpha_reg_decay_rate', type=float, default=1.0,
                    help='Decay rate multiplier for alpha regularization per epoch after warmup')
parser.add_argument('--offset_reg', type=float, default=0.0,
                    help='Regularization coefficient for activation offset deviation from initial')

# Weight clipping parameters
parser.add_argument('--weight_clip_val', type=float, default=None,
                    help='Max absolute value for weight clipping after each update')
parser.add_argument('--weight_clip_norm', type=float, default=None,
                    help='Max norm for weight clipping after each update')

# Hardware specifications
parser.add_argument('--n_threads', type=int, default=6,
                    help='number of threads for data loading')
parser.add_argument('--cpu', action='store_true',
                    help='use cpu only')
parser.add_argument('--n_GPUs', type=int, default=1,
                    help='number of GPUs')
parser.add_argument('--seed', type=int, default=1,
                    help='random seed')

# Data specifications
parser.add_argument('--dir_data', type=str, default='/hy-tmp/EDSR',
                    help='dataset directory')
parser.add_argument('--dir_demo', type=str, default='../test',
                    help='demo image directory')
parser.add_argument('--data_train', type=str, default='DIV2K',
                    help='train dataset name')
parser.add_argument('--data_test', type=str, default='DIV2K',
                    help='test dataset name')
parser.add_argument('--data_range', type=str, default='1-800/801-810',
                    help='train/test data range')
parser.add_argument('--ext', type=str, default='sep',
                    help='dataset file extension')
parser.add_argument('--scale', type=str, default='4',
                    help='super resolution scale')
parser.add_argument('--patch_size', type=int, default=192,
                    help='output patch size')
parser.add_argument('--rgb_range', type=int, default=255,
                    help='maximum value of RGB')
parser.add_argument('--n_colors', type=int, default=3,
                    help='number of color channels to use')
parser.add_argument('--chop', action='store_true',
                    help='enable memory-efficient forward')
parser.add_argument('--no_augment', action='store_true',
                    help='do not use data augmentation')

# Model specifications
parser.add_argument('--model', default='EDSR',
                    help='model name')

parser.add_argument('--act', type=str, default='relu',
                    help='activation function')
parser.add_argument('--pre_train', type=str, default='',
                    help='pre-trained model directory')
parser.add_argument('--extend', type=str, default='.',
                    help='pre-trained model directory')
parser.add_argument('--n_resblocks', type=int, default=16,
                    help='number of residual blocks')
parser.add_argument('--n_feats', type=int, default=64,
                    help='number of feature maps')
parser.add_argument('--res_scale', type=float, default=1,
                    help='residual scaling')
parser.add_argument('--shift_mean', default=True,
                    help='subtract pixel mean from the input')
parser.add_argument('--dilation', action='store_true',
                    help='use dilated convolution')
parser.add_argument('--precision', type=str, default='single',
                    choices=('single', 'half'),
                    help='FP precision for test (single | half)')

# Option for Residual dense network (RDN)
parser.add_argument('--G0', type=int, default=64,
                    help='default number of filters. (Use in RDN)')
parser.add_argument('--RDNkSize', type=int, default=3,
                    help='default kernel size. (Use in RDN)')
parser.add_argument('--RDNconfig', type=str, default='B',
                    help='parameters config of RDN. (Use in RDN)')

# Option for Residual channel attention network (RCAN)
parser.add_argument('--n_resgroups', type=int, default=10,
                    help='number of residual groups')
parser.add_argument('--reduction', type=int, default=16,
                    help='number of feature maps reduction')

# Training specifications
parser.add_argument('--reset', action='store_true',
                    help='reset the training')
parser.add_argument('--test_every', type=int, default=1000,
                    help='do test per every N batches')
parser.add_argument('--epochs', type=int, default=350,
                    help='number of epochs to train')
parser.add_argument('--batch_size', type=int, default=16,
                    help='input batch size for training')
parser.add_argument('--split_batch', type=int, default=1,
                    help='split the batch into smaller chunks')
parser.add_argument('--self_ensemble', action='store_true',
                    help='use self-ensemble method for test')
parser.add_argument('--test_only', action='store_true',
                    help='set this option to test the model')
parser.add_argument('--gan_k', type=int, default=1,
                    help='k value for adversarial loss')

# Optimization specifications
parser.add_argument('--lr', type=float, default=1e-4,
                    help='learning rate')
parser.add_argument('--decay', type=str, default='200',
                    help='learning rate decay type')
parser.add_argument('--gamma', type=float, default=0.5,
                    help='learning rate decay factor for step decay')
parser.add_argument('--optimizer', default='ADAM',
                    choices=('SGD', 'ADAM', 'RMSprop'),
                    help='optimizer to use (SGD | ADAM | RMSprop)')
parser.add_argument('--momentum', type=float, default=0.9,
                    help='SGD momentum')
parser.add_argument('--betas', type=tuple, default=(0.9, 0.999),
                    help='ADAM beta')
parser.add_argument('--epsilon', type=float, default=1e-8,
                    help='ADAM epsilon for numerical stability')
parser.add_argument('--weight_decay', type=float, default=0,
                    help='weight decay')
parser.add_argument('--gclip', type=float, default=0,
                    help='gradient clipping threshold (0 = no clipping)')

# Loss specifications
parser.add_argument('--loss', type=str, default='1*L1',
                    help='loss function configuration')
parser.add_argument('--skip_threshold', type=float, default=1e8,
                    help='skipping batch that has large error')

# Log specifications
parser.add_argument('--save', type=str, default='test',
                    help='file name to save')
parser.add_argument('--load', type=str, default='',
                    help='file name to load')
parser.add_argument('--resume', type=int, default=0,
                    help='resume from specific checkpoint')
parser.add_argument('--save_models', action='store_true',
                    help='save all intermediate models')
parser.add_argument('--print_every', type=int, default=100,
                    help='how many batches to wait before logging training status')
parser.add_argument('--save_results', action='store_true',
                    help='save output results')
parser.add_argument('--save_gt', action='store_true',
                    help='save low-resolution and high-resolution images together')

args = parser.parse_args()
template.set_template(args)

args.scale = list(map(lambda x: int(x), args.scale.split('+')))
args.data_train = args.data_train.split('+')
args.data_test = args.data_test.split('+')

if args.epochs == 0:
    args.epochs = 1e8

for arg in vars(args):
    if vars(args)[arg] == 'True':
        vars(args)[arg] = True
    elif vars(args)[arg] == 'False':
        vars(args)[arg] = False
