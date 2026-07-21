import os
import torch
import shutil
import numpy as np

class AverageMeter(object):
    """计算并存储平均值和当前值"""
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)

def accuracy(output, target, topk=(1,)):
    """计算topk准确率"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res

def save_checkpoint(state, is_best, output_dir):
    """保存模型检查点"""
    filename = os.path.join(output_dir, 'checkpoint.pth')
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, os.path.join(output_dir, 'model_best.pth'))

def load_checkpoint(checkpoint_path):
    """加载模型检查点"""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"检查点文件不存在: {checkpoint_path}")
    
    # 使用CPU加载模型，避免GPU内存问题
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    return checkpoint

def set_seed(seed):
    """设置随机种子"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def adjust_learning_rate(optimizer, epoch, initial_lr, warmup_epochs=5, decay_epochs=30, min_lr=1e-6):
    """
    调整学习率
    
    Args:
        optimizer: 优化器
        epoch: 当前轮次
        initial_lr: 初始学习率
        warmup_epochs: 预热轮次
        decay_epochs: 衰减轮次
        min_lr: 最小学习率
    """
    # 预热阶段
    if epoch < warmup_epochs:
        lr = initial_lr * (epoch + 1) / warmup_epochs
    else:
        # 余弦衰减
        progress = (epoch - warmup_epochs) / decay_epochs
        progress = min(progress, 1.0)
        cosine_decay = 0.5 * (1 + np.cos(np.pi * progress))
        lr = max(min_lr, initial_lr * cosine_decay)
    
    # 更新优化器学习率
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    
    return lr 