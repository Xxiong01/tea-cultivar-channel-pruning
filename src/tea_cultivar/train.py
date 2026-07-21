import os
import sys
import time
import subprocess
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
from tqdm import tqdm
import numpy as np
from pathlib import Path
import pandas as pd

from . import config
from .models.multitask_model import MultitaskModel
from .data.dataset import TeaLeafDataset, get_data_transforms, TeaLeafMixupDataset
from .utils.utils import AverageMeter, accuracy, save_checkpoint
from .utils.logger import setup_logger

def parse_args():
    parser = argparse.ArgumentParser(description='茶叶品种分类训练')
    
    parser.add_argument('--backbone', type=str, default='resnet50',
                        choices=['resnet50', 'vit_b_16', 'convnext_tiny', 
                                'efficientnet_b3', 'mobilenet_v3_large'],
                        help='骨干网络')
    parser.add_argument('--batch_size', type=int, default=config.BATCH_SIZE, help='批大小')
    parser.add_argument('--epochs', type=int, default=config.NUM_EPOCHS, help='训练轮数')
    parser.add_argument('--lr', type=float, default=config.LEARNING_RATE, help='学习率')
    parser.add_argument('--weight_decay', type=float, default=config.WEIGHT_DECAY, help='权重衰减')
    parser.add_argument('--device', type=str, default=config.DEVICE, help='设备')
    parser.add_argument('--num_workers', type=int, default=config.NUM_WORKERS, help='数据加载线程数')
    parser.add_argument('--output_dir', type=str, default=config.OUTPUT_DIR, help='输出目录')
    parser.add_argument('--log_dir', type=str, default=config.LOG_DIR, help='日志目录')
    parser.add_argument('--input_size', type=int, default=None, help='输入图像大小，为空则根据模型自动选择')
    parser.add_argument('--augment', type=str, default='normal', 
                        choices=['normal', 'strong', 'very_strong'],
                        help='数据增强级别')
    parser.add_argument('--mixup', action='store_true', default=config.DATA_AUGMENTATION["use_mixup"], 
                        help='使用MixUp数据增强')
    parser.add_argument('--mixup_alpha', type=float, default=config.DATA_AUGMENTATION["mixup_alpha"], 
                        help='MixUp alpha参数')
    parser.add_argument('--quiet', action='store_true', default=False, 
                        help='安静模式，减少输出信息')
    parser.add_argument('--progress_markers', action='store_true', default=False, 
                        help='添加进度标记以便主程序跟踪')
    
    return parser.parse_args()

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """MixUp损失计算函数"""
    loss_a = criterion(pred, y_a)
    loss_b = criterion(pred, y_b)
    
    # 确保返回标量值
    if isinstance(loss_a, torch.Tensor) and loss_a.dim() > 0:
        loss_a = loss_a.mean()
    if isinstance(loss_b, torch.Tensor) and loss_b.dim() > 0:
        loss_b = loss_b.mean()
        
    return lam * loss_a + (1 - lam) * loss_b

def flush_progress(pbar, force_refresh=False):
    """强制刷新进度条显示"""
    if hasattr(pbar, 'refresh'):
        pbar.refresh()
    sys.stdout.flush()
    if force_refresh:
        time.sleep(0.01)  # 很小的延迟，给终端刷新的时间

def train_epoch(model, train_loader, criterion, optimizer, device, logger, use_mixup=False, quiet=False, progress_markers=False):
    model.train()
    
    losses = AverageMeter('Loss', ':.4e')
    accs = AverageMeter('Acc', ':6.2f')
    
    # 使用单独的AverageMeter来跟踪不同批次的准确率
    train_acc_meter = AverageMeter('TrainAcc', ':6.2f')
    
    # 保存所有预测结果和标签
    all_preds = []
    all_targets = []
    
    total_batches = len(train_loader)
    batch_report_interval = max(1, total_batches // 20)  # 报告大约20次
    
    # 在安静模式下，只使用描述而不显示进度条
    if not quiet:
        pbar = tqdm(train_loader, 
                   desc='训练中', 
                   ascii=True,  # 使用ASCII字符提高兼容性
                   mininterval=1.0,  # 更新间隔设为1秒
                   position=0,
                   leave=True)
    else:
        pbar = train_loader
        # 在安静模式下打印一个简单的提示
        print(f"训练中... 共 {len(train_loader)} 批次")
        
    for batch_idx, batch in enumerate(pbar):
        images = batch['image'].to(device)
        targets = batch['label'].to(device)
        
        # 前向传播
        outputs = model(images)
        
        # 计算损失
        if use_mixup and 'mix_label' in batch:
            # MixUp 损失计算
            mix_targets = batch['mix_label'].to(device)
            lam = batch['lam'].to(device)
            
            # 确保lam是标量
            if lam.dim() > 0:
                lam = lam.mean()
                
            # 计算混合损失
            loss = mixup_criterion(
                criterion, outputs, 
                targets, mix_targets, 
                lam
            )
            
            # MixUp情况下的准确率计算 - 对主标签计算准确率
            acc = accuracy(outputs, targets)[0]
        else:
            # 普通损失计算
            loss = criterion(outputs, targets)
            
            # 确保损失是标量
            if loss.dim() > 0:
                loss = loss.mean()
                
            # 计算准确率 - 改进版本
            _, preds = torch.max(outputs, 1)
            
            # 累积预测和标签，用于计算整体准确率
            all_preds.extend(preds.detach().cpu().numpy())
            all_targets.extend(targets.detach().cpu().numpy())
            
            # 计算当前批次准确率
            correct = (preds == targets).float().sum()
            batch_accuracy = 100.0 * correct / targets.size(0)
            acc = torch.tensor([batch_accuracy], device=device)
            
            # 更新训练准确率计量器
            train_acc_meter.update(batch_accuracy.item(), targets.size(0))
        
        # 更新统计指标
        losses.update(loss.item(), images.size(0))
        accs.update(acc.item(), images.size(0))
        
        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        # 添加梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # 只在非安静模式下更新进度条
        if not quiet and hasattr(pbar, 'set_postfix'):
            pbar.set_postfix({
                'loss': f'{losses.avg:.4f}',
                'acc': f'{train_acc_meter.avg:.2f}%'
            })
            flush_progress(pbar, (batch_idx % 10 == 0))  # 每10个批次强制刷新一次
        
        # 在安静模式下定期打印进度
        if quiet and (batch_idx + 1) % 100 == 0:
            print(f"训练进度: {batch_idx+1}/{len(train_loader)} 批次", flush=True)
        
        # 定期输出batch级别的进度标记
        if progress_markers and (batch_idx + 1) % batch_report_interval == 0:
            # 计算当前进度百分比
            progress_percent = 100.0 * (batch_idx + 1) / total_batches
            print(f"PROGRESS_MARKER: BATCH_PROGRESS:train:{progress_percent:.1f}:{batch_idx+1}:{total_batches}:{losses.avg:.4f}:{train_acc_meter.avg:.2f}", flush=True)
        
        # 记录每100批次的训练情况，在安静模式下减少日志频率
        log_interval = 500 if quiet else 100
        if (batch_idx + 1) % log_interval == 0 or (batch_idx + 1) == len(train_loader):
            logger.info(f"Train - Batch: [{batch_idx+1}/{len(train_loader)}], "
                        f"LR: {optimizer.param_groups[0]['lr']:.6f}, "
                        f"损失: {losses.avg:.4f}, "
                        f"准确率: {train_acc_meter.avg:.2f}%")
    
    # 计算整体训练准确率
    if all_preds and all_targets:
        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)
        overall_accuracy = 100.0 * np.sum(all_preds == all_targets) / len(all_targets)
        logger.info(f"整体训练准确率: {overall_accuracy:.2f}%")
    else:
        overall_accuracy = accs.avg
    
    return {
        'loss': losses.avg,
        'acc': overall_accuracy
    }

def validate(model, val_loader, criterion, device, logger, prefix="Val", quiet=False, progress_markers=False):
    model.eval()
    
    losses = AverageMeter('Loss', ':.4e')
    accs = AverageMeter('Acc', ':6.2f')
    
    total_batches = len(val_loader)
    batch_report_interval = max(1, total_batches // 10)  # 验证集通常较小，报告约10次
    
    with torch.no_grad():
        # 在安静模式下，只使用描述而不显示进度条
        if not quiet:
            pbar = tqdm(val_loader, 
                       desc=f'{prefix}中',
                       ascii=True,  # 使用ASCII字符提高兼容性
                       mininterval=1.0,  # 更新间隔设为1秒
                       position=0,
                       leave=True)
        else:
            pbar = val_loader
            # 在安静模式下打印一个简单的提示
            print(f"{prefix}验证中... 共 {len(val_loader)} 批次")
            
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(device)
            targets = batch['label'].to(device)
            
            # 前向传播
            outputs = model(images)
            
            # 计算损失
            loss = criterion(outputs, targets)
            
            # 确保损失是标量
            if loss.dim() > 0:
                loss = loss.mean()
                
            # 计算准确率
            acc = accuracy(outputs, targets)[0]
            
            # 更新统计指标
            losses.update(loss.item(), images.size(0))
            accs.update(acc.item(), images.size(0))
            
            # 只在非安静模式下更新进度条
            if not quiet and hasattr(pbar, 'set_postfix'):
                pbar.set_postfix({
                    'loss': f'{losses.avg:.4f}',
                    'acc': f'{accs.avg:.2f}%'
                })
                flush_progress(pbar, (batch_idx % 10 == 0))  # 每10个批次强制刷新一次
                
            # 在安静模式下定期打印进度
            if quiet and (batch_idx + 1) % 50 == 0:
                print(f"{prefix}验证进度: {batch_idx+1}/{len(val_loader)} 批次", flush=True)
            
            # 定期输出batch级别的进度标记
            if progress_markers and (batch_idx + 1) % batch_report_interval == 0:
                # 计算当前进度百分比
                progress_percent = 100.0 * (batch_idx + 1) / total_batches
                print(f"PROGRESS_MARKER: BATCH_PROGRESS:val:{progress_percent:.1f}:{batch_idx+1}:{total_batches}:{losses.avg:.4f}:{accs.avg:.2f}", flush=True)
    
    # 记录完整验证结果
    logger.info(f"{prefix} 结果 - 损失: {losses.avg:.4f}, 准确率: {accs.avg:.2f}%")
    
    return {
        'loss': losses.avg,
        'acc': accs.avg
    }

def main():
    args = parse_args()
    
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 创建输出目录和日志目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_name = args.backbone
    output_dir = os.path.join(args.output_dir, f"{model_name}_{timestamp}")
    log_dir = os.path.join(args.log_dir, f"{model_name}_{timestamp}")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    
    # 设置日志记录器
    logger = setup_logger(f"{model_name}", log_dir)
    
    # 如果没有指定输入大小，从配置中获取
    if args.input_size is None:
        args.input_size = config.MODEL_CONFIGS[args.backbone]["input_size"]
        logger.info(f"从配置中获取输入大小: {args.input_size}x{args.input_size}")
    
    # 记录训练配置
    logger.info(f"训练配置:")
    logger.info(f"模型: {args.backbone}")
    logger.info(f"批大小: {args.batch_size}")
    logger.info(f"训练轮数: {args.epochs}")
    logger.info(f"学习率: {args.lr}")
    logger.info(f"权重衰减: {args.weight_decay}")
    logger.info(f"设备: {args.device}")
    logger.info(f"数据加载线程数: {args.num_workers}")
    logger.info(f"输出目录: {output_dir}")
    logger.info(f"日志目录: {log_dir}")
    logger.info(f"输入图像大小: {args.input_size}")
    logger.info(f"数据增强级别: {args.augment}")
    logger.info(f"使用MixUp: {args.mixup}")
    if args.mixup:
        logger.info(f"MixUp alpha: {args.mixup_alpha}")
    logger.info(f"安静模式: {args.quiet}")
    logger.info(f"进度标记: {args.progress_markers}")
    
    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    
    # 加载数据集，根据模型调整输入大小并应用增强
    train_transform, val_transform = get_data_transforms(
        input_size=args.input_size, 
        augment_level=args.augment
    )
    
    train_dataset = TeaLeafDataset(
        root_dir=config.TRAIN_DIR,
        transform=train_transform,
        is_train=True
    )
    
    # 如果使用MixUp，则包装训练数据集
    if args.mixup:
        train_dataset = TeaLeafMixupDataset(train_dataset, alpha=args.mixup_alpha)
        logger.info(f"已应用MixUp数据增强，alpha={args.mixup_alpha}")
    
    val_dataset = TeaLeafDataset(
        root_dir=config.VAL_DIR,
        transform=val_transform,
        is_train=False
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    logger.info(f"训练集大小: {len(train_dataset)}, 验证集大小: {len(val_dataset)}")
    
    # 创建模型
    model = MultitaskModel(
        backbone_name=args.backbone,
        num_variety_classes=config.NUM_VARIETY_CLASSES,
        num_side_classes=config.NUM_SIDE_CLASSES,
        pretrained=True
    )
    model = model.to(device)
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=args.lr * 0.8,  # 稍微降低学习率
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),  # 添加beta参数
        eps=1e-8
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # 记录模型信息
    logger.info(f"模型: {model.get_name()}")
    logger.info(f"特征维度: {model.feature_dim}")
    logger.info(f"品种分类数量: {config.NUM_VARIETY_CLASSES}")
    
    # 训练循环
    best_acc = 0.0
    start_time = time.time()
    for epoch in range(args.epochs):
        logger.info(f"\n第 {epoch+1}/{args.epochs} 轮")
        epoch_start = time.time()
        
        # 输出进度标记 - 轮次开始
        if args.progress_markers:
            # 直接使用sys.stdout确保输出到控制台
            print(f"PROGRESS_MARKER: EPOCH_START:{epoch+1}", flush=True)
        
        # 训练
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, logger, 
            use_mixup=args.mixup, quiet=args.quiet, progress_markers=args.progress_markers
        )
        
        # 验证
        val_metrics = validate(model, val_loader, criterion, device, logger, quiet=args.quiet, progress_markers=args.progress_markers)
        
        # 学习率调度
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # 保存最佳模型
        current_acc = val_metrics['acc']
        is_best = current_acc > best_acc
        if is_best:
            best_acc = current_acc
            logger.info(f"找到新的最佳分类模型! 准确率: {best_acc:.2f}%")
        
        save_checkpoint({
            'epoch': epoch + 1,
            'model_name': args.backbone,
            'state_dict': model.state_dict(),
            'best_acc': best_acc,
            'optimizer': optimizer.state_dict(),
            'acc': val_metrics['acc'],
            'augment_level': args.augment,
            'mixup': args.mixup,
            'mixup_alpha': args.mixup_alpha if args.mixup else None,
        }, is_best, output_dir)
        
        # 计算当前epoch耗时
        epoch_time = time.time() - epoch_start
        
        # 记录当前轮的详细结果
        logger.info(f"Epoch {epoch+1}/{args.epochs} 摘要:")
        logger.info(f"学习率: {current_lr:.6f}")
        logger.info(f"训练 - 损失: {train_metrics['loss']:.4f}, 准确率: {train_metrics['acc']:.2f}%")
        logger.info(f"验证 - 损失: {val_metrics['loss']:.4f}, 准确率: {val_metrics['acc']:.2f}%")
        logger.info(f"当前准确率: {val_metrics['acc']:.2f}%, 最佳准确率: {best_acc:.2f}%")
        logger.info(f"本轮用时: {epoch_time:.2f}秒")
        
        # 输出进度标记 - 指标
        if args.progress_markers:
            print(f"PROGRESS_MARKER: METRICS:train_loss:{train_metrics['loss']:.6f}:"
                  f"train_acc:{train_metrics['acc']:.6f}:"
                  f"val_loss:{val_metrics['loss']:.6f}:"
                  f"val_acc:{val_metrics['acc']:.6f}", flush=True)
            
        # 输出进度标记 - 轮次结束
        if args.progress_markers:
            print(f"PROGRESS_MARKER: EPOCH_END:{epoch+1}", flush=True)
    
    # 训练结束，记录总用时
    total_time = time.time() - start_time
    logger.info(f"\n训练完成! 总用时: {total_time/60:.2f}分钟")
    logger.info(f"最佳准确率: {best_acc:.2f}%")

if __name__ == "__main__":
    main() 
