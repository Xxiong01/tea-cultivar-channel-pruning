import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
from .. import config
import numpy as np
import random
import math
import cv2

class TeaLeafDataset(Dataset):
    def __init__(self, root_dir, variety_classes=None, transform=None, is_train=True):
        """
        茶叶数据集
        
        Args:
            root_dir: 数据目录路径
            variety_classes: 包含所有品种名称的列表，为空则使用config.VARIETY_CLASSES
            transform: 图像变换
            is_train: 是否为训练数据集
        """
        self.root_dir = root_dir
        self.transform = transform
        self.is_train = is_train

        if variety_classes is None:
            variety_classes = config.VARIETY_CLASSES
        
        self.samples = []
        self.variety_to_idx = {v: i for i, v in enumerate(variety_classes)}
        self.side_to_idx = {'正面': 0, '背面': 0, '反面': 1}  # 增加对"反面"的支持
        
        print(f"正在加载数据集: {root_dir}")
        
        # 遍历数据集目录
        for variety in os.listdir(root_dir):
            variety_path = os.path.join(root_dir, variety)
            if os.path.isdir(variety_path):
                # 检查是否为旧格式目录结构（包含"正面"和"背面"子目录）
                old_format = False
                variety_samples_count = 0
                
                for side in os.listdir(variety_path):
                    side_path = os.path.join(variety_path, side)
                    if os.path.isdir(side_path) and (side == '正面' or side == '背面' or side == '反面'):
                        old_format = True
                        side_count = 0
                        for img_name in os.listdir(side_path):
                            if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                                img_path = os.path.join(side_path, img_name)
                                variety_label = self.variety_to_idx.get(variety, 0)
                                side_label = self.side_to_idx.get(side, 0)
                                
                                self.samples.append((img_path, variety_label, side_label))
                                side_count += 1
                        
                        variety_samples_count += side_count
                        print(f"  - 旧目录结构: {variety}/{side}，找到 {side_count} 张图像")
                
                # 如果不是旧格式，检查新格式（如"C2背面_sorted"）
                if not old_format:
                    # 首先收集所有可能的子目录
                    subdirs = []
                    for dir_name in os.listdir(variety_path):
                        dir_path = os.path.join(variety_path, dir_name)
                        if os.path.isdir(dir_path):
                            subdirs.append((dir_name, dir_path))
                    
                    # 分析目录名以识别正面和背面
                    for dir_name, dir_path in subdirs:
                        # 确定这是正面还是背面目录
                        side = None
                        dir_name_lower = dir_name.lower()
                        
                        # 更灵活的正反面检测
                        if '正面' in dir_name:
                            side = '正面'
                        elif '背面' in dir_name or '反面' in dir_name:
                            side = '背面'  # 统一使用"背面"标签
                        
                        # 尝试从文件内容推断
                        if side is None and len(subdirs) == 2:
                            # 如果只有两个子目录，而且一个已经确定为正面或背面，则另一个是相反的
                            other_dir = [d for d in subdirs if d[0] != dir_name][0]
                            other_name = other_dir[0].lower()
                            
                            if ('正面' in other_name) and (not ('背面' in dir_name_lower or '反面' in dir_name_lower)):
                                side = '背面'
                            elif ('背面' in other_name or '反面' in other_name) and (not '正面' in dir_name_lower):
                                side = '正面'
                        
                        # 处理找到的目录
                        if side is not None:
                            side_count = 0
                            for img_name in os.listdir(dir_path):
                                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                                    img_path = os.path.join(dir_path, img_name)
                                    variety_label = self.variety_to_idx.get(variety, 0)
                                    side_label = self.side_to_idx.get(side, 0)
                                    
                                    self.samples.append((img_path, variety_label, side_label))
                                    side_count += 1
                            
                            variety_samples_count += side_count
                            print(f"  - 新目录结构: {variety}/{dir_name}，找到 {side_count} 张图像, 识别为{side}")
                        else:
                            # 如果无法确定是正面还是背面，假定为正面
                            side_count = 0
                            side = '正面'  # 默认为正面
                            for img_name in os.listdir(dir_path):
                                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                                    img_path = os.path.join(dir_path, img_name)
                                    variety_label = self.variety_to_idx.get(variety, 0)
                                    side_label = self.side_to_idx.get(side, 0)
                                    
                                    self.samples.append((img_path, variety_label, side_label))
                                    side_count += 1
                            
                            variety_samples_count += side_count
                            print(f"  - 无法识别面向的目录: {variety}/{dir_name}，找到 {side_count} 张图像，默认为{side}")
                
                if variety_samples_count == 0:
                    print(f"  警告: 品种 {variety} 未找到任何图像样本")
                else:
                    print(f"  品种 {variety} 总共找到 {variety_samples_count} 张图像")
        
        print(f"数据集加载完成，总共 {len(self.samples)} 张图像")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, variety_label, side_label = self.samples[idx]
        
        # 部分原始 JPEG 超过 1 亿像素。先请求解码器按训练所需尺度降采样，
        # 避免验证或训练时展开完整像素阵列而耗尽内存。
        with Image.open(img_path) as source:
            pixels = source.width * source.height
            if source.format in {'JPEG', 'MPO'}:
                # Decode JPEGs with OpenCV.  Pillow's conversion path can
                # fragment memory in long-lived Windows DataLoader workers.
                # Large JPEGs are decoded at a reduced resolution; the model
                # transform subsequently standardizes every input to 448 px.
                encoded = np.fromfile(img_path, dtype=np.uint8)
                if pixels > 4_000_000:
                    reduction = cv2.IMREAD_REDUCED_COLOR_4
                elif pixels > 1_000_000:
                    reduction = cv2.IMREAD_REDUCED_COLOR_2
                else:
                    reduction = cv2.IMREAD_COLOR
                array = cv2.imdecode(encoded, reduction)
                if array is None:
                    raise OSError(f"Cannot read image: {img_path}")
                img = Image.fromarray(cv2.cvtColor(array, cv2.COLOR_BGR2RGB))
            else:
                if source.format == 'JPEG':
                    source.draft('RGB', (1024, 1024))
                img = source.convert('RGB')
        
        # 应用变换
        if self.transform:
            img = self.transform(img)
        
        return {
            'image': img,
            'label': torch.tensor(variety_label, dtype=torch.long),  # 使用品种标签作为主要标签
            'variety_label': torch.tensor(variety_label, dtype=torch.long),
            'side_label': torch.tensor(side_label, dtype=torch.long)
        }

class GaussianNoise(object):
    """
    添加高斯噪声
    """
    def __init__(self, mean=0., std=0.1):
        self.mean = mean
        self.std = std
        
    def __call__(self, tensor):
        return tensor + torch.randn(tensor.size()) * self.std + self.mean
    
class MixUp(object):
    """
    MixUp 数据增强
    """
    def __init__(self, alpha=0.2):
        self.alpha = alpha
        
    def __call__(self, batch):
        """
        batch: 字典，包含 'image', 'variety_label', 'side_label'
        """
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1
            
        batch_size = batch['image'].size(0)
        index = torch.randperm(batch_size)
        
        mixed_image = lam * batch['image'] + (1 - lam) * batch['image'][index]
        batch['image'] = mixed_image
        batch['lam'] = lam
        batch['index'] = index
        
        return batch

class RandomErasing(object):
    """
    随机擦除增强
    """
    def __init__(self, p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0):
        self.p = p
        self.scale = scale
        self.ratio = ratio
        self.value = value
        
    def __call__(self, img):
        if random.random() > self.p:
            return img
            
        # 获取图像尺寸
        C, H, W = img.shape
        area = H * W
        
        # 尝试10次
        for _ in range(10):
            target_area = random.uniform(self.scale[0], self.scale[1]) * area
            aspect_ratio = random.uniform(self.ratio[0], self.ratio[1])
            
            h = int(round(math.sqrt(target_area * aspect_ratio)))
            w = int(round(math.sqrt(target_area / aspect_ratio)))
            
            if w < W and h < H:
                x1 = random.randint(0, W - w)
                y1 = random.randint(0, H - h)
                
                img[:, y1:y1+h, x1:x1+w] = self.value
                return img
                
        return img

def get_strong_data_augmentations(input_size=224, augment_level='strong'):
    """
    获取更强的数据增强变换
    
    Args:
        input_size: 输入图像尺寸
        augment_level: 增强级别，可选 'normal', 'strong', 'very_strong'
    """
    print(f"设置数据变换尺寸为: {input_size}x{input_size}, 增强级别: {augment_level}")
    
    # 基础数据增强
    basic_transforms = [
        transforms.RandomResizedCrop(input_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
    ]
    
    # 颜色抖动
    color_jitter = transforms.ColorJitter(
        brightness=0.2, 
        contrast=0.2, 
        saturation=0.2, 
        hue=0.1
    )
    
    # 根据增强级别添加不同的增强方法
    if augment_level == 'normal':
        train_transform_list = basic_transforms + [color_jitter]
    elif augment_level == 'strong':
        train_transform_list = basic_transforms + [
            color_jitter,
            transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.5),
            transforms.RandomAutocontrast(p=0.3),
        ]
    else:  # very_strong
        train_transform_list = basic_transforms + [
            color_jitter,
            transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.5),
            transforms.RandomAutocontrast(p=0.3),
            transforms.RandomPerspective(distortion_scale=0.3, p=0.5),
            transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.8, 1.2)),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        ]
    
    # 添加基本转换
    train_transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    
    # 对于非常强的增强，添加随机擦除
    if augment_level == 'very_strong':
        try:
            train_transform_list.append(RandomErasing(p=0.3))
        except:
            print("警告: 随机擦除需要 math 库，已跳过")
    
    train_transforms = transforms.Compose(train_transform_list)
    
    # 验证集变换保持不变
    val_transforms = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    return train_transforms, val_transforms

def get_data_transforms(input_size=224, augment_level='strong'):
    """
    获取训练和验证的数据变换
    
    Args:
        input_size: 输入图像尺寸，现在通常为448（所有模型的标准尺寸）
        augment_level: 数据增强级别，可选 'normal', 'strong', 'very_strong'
    """
    return get_strong_data_augmentations(input_size, augment_level)

class TeaLeafMixupDataset(Dataset):
    """
    支持MixUp的茶叶数据集包装器
    """
    def __init__(self, dataset, alpha=0.2):
        self.dataset = dataset
        self.alpha = alpha
        
    def __len__(self):
        return len(self.dataset)
        
    def __getitem__(self, idx):
        sample1 = self.dataset[idx]
        
        # 在训练时执行MixUp
        if self.alpha > 0:
            # 随机选择另一个样本
            idx2 = random.randint(0, len(self.dataset) - 1)
            sample2 = self.dataset[idx2]
            
            # 生成混合权重 (标量值)
            lam = float(np.random.beta(self.alpha, self.alpha))
            
            # MixUp图像 (张量操作)
            mixed_image = lam * sample1['image'] + (1 - lam) * sample2['image']
            
            # 返回混合数据，确保lam是单个浮点数
            return {
                'image': mixed_image,
                'label': sample1['label'],
                'mix_label': sample2['label'],
                'lam': torch.tensor(lam, dtype=torch.float),
                # 保留原始标签以便兼容
                'variety_label': sample1['variety_label'],
                'side_label': sample1['side_label'],
                'mix_variety_label': sample2['variety_label'],
                'mix_side_label': sample2['side_label']
            }
        
        # 如果不使用MixUp，添加占位变量
        sample1['mix_label'] = sample1['label']
        sample1['mix_variety_label'] = sample1['variety_label']
        sample1['mix_side_label'] = sample1['side_label']
        sample1['lam'] = torch.tensor(1.0, dtype=torch.float)
        
        return sample1 
