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
        self.ssim_log = torch.zeros(1, len(self.loader_test), len(self.scale))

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
                    self.ssim_log[0, idx_data, idx_scale] += utility.calc_ssim(
                            sr, hr, scale, dataset=d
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
                self.ssim_log[0, idx_data, idx_scale] /= len(d)
                self.ckp.write_log('[{} x{}]\tSSIM: {:.4f}'.format(
                    d.dataset.name, scale, self.ssim_log[0, idx_data, idx_scale]
                    ))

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


