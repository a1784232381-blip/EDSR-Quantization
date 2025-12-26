import os
import math
import time
import datetime
from multiprocessing import Process
from multiprocessing import Queue
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import numpy as np
import imageio

import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lrs

class timer():
    def __init__(self):
        self.acc = 0
        self.tic()

    def tic(self):
        self.t0 = time.time()

    def toc(self, restart=False):
        diff = time.time() - self.t0
        if restart: self.t0 = time.time()
        return diff

    def hold(self):
        self.acc += self.toc()

    def release(self):
        ret = self.acc
        self.acc = 0

        return ret

    def reset(self):
        self.acc = 0

def bg_target(queue):
    while True:
        if not queue.empty():
            filename, tensor = queue.get()
            if filename is None: break
            imageio.imwrite(filename, tensor.numpy())

class checkpoint():
    def __init__(self, args):
        self.args = args
        self.ok = True
        self.log = torch.Tensor()
        now = datetime.datetime.now().strftime('%Y-%m-%d-%H:%M:%S')

        if not args.load:
            if not args.save:
                args.save = now
            self.dir = os.path.join('..', 'experiment', args.save)
        else:
            self.dir = os.path.join('..', 'experiment', args.load)
            if os.path.exists(self.dir):
                self.log = torch.load(self.get_path('psnr_log.pt'))
                print('Continue from epoch {}...'.format(len(self.log)))
            else:
                args.load = ''

        if args.reset:
            os.system('rm -rf ' + self.dir)
            args.load = ''

        os.makedirs(self.dir, exist_ok=True)
        os.makedirs(self.get_path('model'), exist_ok=True)
        for d in args.data_test:
            os.makedirs(self.get_path('results-{}'.format(d)), exist_ok=True)

        open_type = 'a' if os.path.exists(self.get_path('log.txt'))else 'w'
        self.log_file = open(self.get_path('log.txt'), open_type)
        with open(self.get_path('config.txt'), open_type) as f:
            f.write(now + '\n\n')
            for arg in vars(args):
                f.write('{}: {}\n'.format(arg, getattr(args, arg)))
            f.write('\n')

        self.n_processes = 8

    def get_path(self, *subdir):
        return os.path.join(self.dir, *subdir)

    def save(self, trainer, epoch, is_best=False):
        trainer.model.save(self.get_path('model'), epoch, is_best=is_best)
        trainer.loss.save(self.dir)
        trainer.loss.plot_loss(self.dir, epoch)

        self.plot_psnr(epoch)
        trainer.optimizer.save(self.dir)
        torch.save(self.log, self.get_path('psnr_log.pt'))

    def add_log(self, log):
        self.log = torch.cat([self.log, log])

    def write_log(self, log, refresh=False):
        print(log)
        self.log_file.write(log + '\n')
        if refresh:
            self.log_file.close()
            self.log_file = open(self.get_path('log.txt'), 'a')

    def done(self):
        self.log_file.close()

    def plot_psnr(self, epoch):
        axis = np.linspace(1, epoch, epoch)
        for idx_data, d in enumerate(self.args.data_test):
            label = 'SR on {}'.format(d)
            fig = plt.figure()
            plt.title(label)
            for idx_scale, scale in enumerate(self.args.scale):
                plt.plot(
                    axis,
                    self.log[:, idx_data, idx_scale].numpy(),
                    label='Scale {}'.format(scale)
                )
            plt.legend()
            plt.xlabel('Epochs')
            plt.ylabel('PSNR')
            plt.grid(True)
            plt.savefig(self.get_path('test_{}.pdf'.format(d)))
            plt.close(fig)

    

    def begin_background(self):
        self.queue = Queue()

        self.process = [
            Process(target=bg_target, args=(self.queue,)) \
            for _ in range(self.n_processes)
        ]
        
        for p in self.process: p.start()

    def end_background(self):
        for _ in range(self.n_processes): self.queue.put((None, None))
        while not self.queue.empty(): time.sleep(1)
        for p in self.process: p.join()

    def save_results(self, dataset, filename, save_list, scale):
        if self.args.save_results:
            filename = self.get_path(
                'results-{}'.format(dataset.dataset.name),
                '{}_x{}_'.format(filename, scale)
            )

            postfix = ('SR', 'LR', 'HR')
            for v, p in zip(save_list, postfix):
                normalized = v[0].mul(255 / self.args.rgb_range)
                tensor_cpu = normalized.byte().permute(1, 2, 0).cpu()
                self.queue.put(('{}{}.png'.format(filename, p), tensor_cpu))

def quantize(img, rgb_range):
    pixel_range = 255 / rgb_range
    return img.mul(pixel_range).clamp(0, 255).round().div(pixel_range)
def _gaussian_window(window_size: int, sigma: float, device=None, dtype=torch.float32):
    """
    生成 2D Gaussian 窗口，形状 [1,1,window_size,window_size]
    """
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    g = torch.exp(-(coords**2) / (2 * sigma * sigma))
    g = g / g.sum()
    window_1d = g.unsqueeze(1)  # [window_size,1]
    window_2d = window_1d @ window_1d.t()  # [window_size,window_size]
    window_2d = window_2d.unsqueeze(0).unsqueeze(0)  # [1,1,window_size,window_size]
    return window_2d

def _ssim_single_channel(img1: torch.Tensor, img2: torch.Tensor, window: torch.Tensor, L: float):
    """
    对单通道图像计算 SSIM，img1 和 img2 形状均为 [1,1,H,W]，window 形状 [1,1,ws,ws]。
    L 为动态范围，如 255.0。
    返回 Python float。
    """
    C1 = (0.01 * L) ** 2
    C2 = (0.03 * L) ** 2
    pad = window.shape[-1] // 2

    # 计算局部均值
    mu1 = F.conv2d(img1, window, padding=pad)
    mu2 = F.conv2d(img2, window, padding=pad)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    # 计算局部方差与协方差
    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad) - mu1_mu2

    # SSIM map
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean().item()

def calc_ssim(sr: torch.Tensor, hr: torch.Tensor, scale: int, dataset=None):
    """
    计算 SSIM。sr, hr: torch.Tensor，形状 [1, C, H, W]；值范围假设接近 [0,255]。
    scale: 当前放大倍数，用于裁剪边缘时并不直接影响 SSIM 计算（这里不做边缘裁剪，因为 SSIM 本身已有局部处理）。
    dataset: 可选，若 dataset.dataset.benchmark 为 True，则先转换到 Y 通道再计算。
    返回一个浮点 SSIM 值。
    """
    # 如果 hr 为空或无效
    if hr.nelement() == 1:
        return 0.0

    # 去 batch 维
    # 假设输入形状为 [1, C, H, W]
    img1 = sr.detach().cpu().float().squeeze(0)  # [C, H, W]
    img2 = hr.detach().cpu().float().squeeze(0)  # [C, H, W]

    # 准备 Gaussian 窗口
    window_size = 11
    sigma = 1.5
    # 在 CPU 上创建
    window = _gaussian_window(window_size, sigma, device='cpu', dtype=torch.float32)

    L = 255.0  # 动态范围

    C, H, W = img1.shape
    shave = scale + 6  # 留出边缘区域

    # 如果多通道
    if C > 1:
        # benchmark 模式下转换到 Y 通道，再计算
        if dataset is not None and getattr(dataset.dataset, 'benchmark', False):
            # 与 calc_psnr 相同的 Y 通道转换系数
            coeffs = torch.tensor([65.738, 129.057, 25.064], dtype=torch.float32).view(3, 1, 1)
            y1 = (img1 * coeffs).sum(dim=0, keepdim=True) / 256.0  # [1, H, W]
            y2 = (img2 * coeffs).sum(dim=0, keepdim=True) / 256.0
            y1 = y1.unsqueeze(0)  # [1,1,H,W]
            y2 = y2.unsqueeze(0)
            # 裁剪边缘部分
            return _ssim_single_channel(y1[..., shave:-shave, shave:-shave], 
                                        y2[..., shave:-shave, shave:-shave], window, L)
        else:
            # 对每个通道分别计算，然后平均
            ssim_sum = 0.0
            for c in range(C):
                ch1 = img1[c:c+1, :, :].unsqueeze(0)  # [1,1,H,W]
                ch2 = img2[c:c+1, :, :].unsqueeze(0)
                # 裁剪边缘部分
                ssim_c = _ssim_single_channel(ch1[..., shave:-shave, shave:-shave], 
                                               ch2[..., shave:-shave, shave:-shave], window, L)
                ssim_sum += ssim_c
            return ssim_sum / C
    else:
        # 单通道
        ch1 = img1.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
        ch2 = img2.unsqueeze(0).unsqueeze(0)
        # 裁剪边缘部分
        return _ssim_single_channel(ch1[..., shave:-shave, shave:-shave], 
                                     ch2[..., shave:-shave, shave:-shave], window, L)


def calc_psnr(sr, hr, scale, rgb_range, dataset=None):
    if hr.nelement() == 1: return 0

    diff = (sr - hr) / rgb_range
    if dataset and dataset.dataset.benchmark:
        shave = scale
        if diff.size(1) > 1:
            gray_coeffs = [65.738, 129.057, 25.064]
            convert = diff.new_tensor(gray_coeffs).view(1, 3, 1, 1) / 256
            diff = diff.mul(convert).sum(dim=1)
    else:
        shave = scale + 6

    valid = diff[..., shave:-shave, shave:-shave]
    mse = valid.pow(2).mean()

    return -10 * math.log10(mse)

def make_optimizer(args, target):
    '''
        make optimizer and scheduler together
    '''
    # optimizer
    trainable = filter(lambda x: x.requires_grad, target.parameters())
    kwargs_optimizer = {'lr': args.lr, 'weight_decay': args.weight_decay}

    if args.optimizer == 'SGD':
        optimizer_class = optim.SGD
        kwargs_optimizer['momentum'] = args.momentum
    elif args.optimizer == 'ADAM':
        optimizer_class = optim.Adam
        kwargs_optimizer['betas'] = args.betas
        kwargs_optimizer['eps'] = args.epsilon
    elif args.optimizer == 'RMSprop':
        optimizer_class = optim.RMSprop
        kwargs_optimizer['eps'] = args.epsilon

    # scheduler
    milestones = list(map(lambda x: int(x), args.decay.split('-')))
    kwargs_scheduler = {'milestones': milestones, 'gamma': args.gamma}
    scheduler_class = lrs.MultiStepLR

    class CustomOptimizer(optimizer_class):
        def __init__(self, *args, **kwargs):
            super(CustomOptimizer, self).__init__(*args, **kwargs)

        def _register_scheduler(self, scheduler_class, **kwargs):
            self.scheduler = scheduler_class(self, **kwargs)

        def save(self, save_dir):
            torch.save(self.state_dict(), self.get_dir(save_dir))

        def load(self, load_dir, epoch=1):
            self.load_state_dict(torch.load(self.get_dir(load_dir)))
            if epoch > 1:
                for _ in range(epoch): self.scheduler.step()

        def get_dir(self, dir_path):
            return os.path.join(dir_path, 'optimizer.pt')

        def schedule(self):
            self.scheduler.step()

        def get_lr(self):
            return self.scheduler.get_lr()[0]

        def get_last_epoch(self):
            return self.scheduler.last_epoch
    
    optimizer = CustomOptimizer(trainable, **kwargs_optimizer)
    optimizer._register_scheduler(scheduler_class, **kwargs_scheduler)
    return optimizer

