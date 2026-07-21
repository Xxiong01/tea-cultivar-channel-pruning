import os
from pathlib import Path

# 数据路径
DATA_ROOT = os.environ.get("TEA3_DATA_ROOT", "D:/code/data-last")
TRAIN_DIR = os.path.join(DATA_ROOT, "train")
VAL_DIR = os.path.join(DATA_ROOT, "val")
TEST_DIR = os.path.join(DATA_ROOT, "test")

# 模型配置（每个模型使用其原生特征维度）
MODEL_CONFIGS = {
    "resnet50": {
        "feature_dim": 2048,  # 原生特征维度
        "pretrained": True,
        "input_size": 448,    # 输入图像大小
    },
    "vit_b_16": {
        "feature_dim": 768,   # 原生特征维度
        "pretrained": True, 
        "input_size": 448,    # 输入尺寸已更改为448x448（使用位置编码插值）
    },
    "convnext_tiny": {
        "feature_dim": 768,   # 原生特征维度
        "pretrained": True,
        "input_size": 448,    # 输入图像大小
    },
    "efficientnet_b3": {
        "feature_dim": 1536,  # 原生特征维度
        "pretrained": True,
        "input_size": 448,    # 输入图像大小
    },
    "mobilenet_v3_large": {
        "feature_dim": 960,   # 原生特征维度
        "pretrained": True,
        "input_size": 448,    # 输入图像大小
    },
}

# 训练配置
BATCH_SIZE = 32  # 增加批量大小以加速训练
NUM_WORKERS = 4
LEARNING_RATE = 3e-4  # 提高初始学习率
WEIGHT_DECAY = 1e-5
NUM_EPOCHS = 18  # 减少轮数，因为模型收敛较快
DEVICE = "cuda"  # 或 "cpu"

# 数据增强配置
DATA_AUGMENTATION = {
    "augment_level": "normal",  # 增加数据增强强度
    "use_mixup": True,         # 启用MixUp数据增强
    "mixup_alpha": 0.2,        # 增加MixUp参数
}

# 类别配置
VARIETY_CLASSES = [
    'FD大白',
    '川沐217',
    '川沐28', 
    '峨眉问春',
    '福选9号',
    '黄金芽',
    '紫娟',
    '紫嫣',
    '马边绿',
    '名山131'
]
NUM_VARIETY_CLASSES = len(VARIETY_CLASSES)
NUM_SIDE_CLASSES = 2  # 正面和背面

# 输出路径
OUTPUT_DIR = "./outputs"
LOG_DIR = "./logs"  # 新增日志目录
Path(OUTPUT_DIR).mkdir(exist_ok=True)
Path(LOG_DIR).mkdir(exist_ok=True)  # 创建日志目录

# 移动端优化配置
MOBILE_OPTIMIZATION = {
    "enabled": True,         # 是否启用移动端优化
    "target_platform": "android",  # 目标平台：android/ios
}

# 量化配置
QUANTIZATION = {
    "enabled": True,          # 是否启用量化
    "qat_enabled": True,      # 是否启用量化感知训练
    "quantization_type": "int8",  # 量化类型：int8/float16
    "per_channel": True,      # 修改为通道级量化以提高精度
    "calibration_samples": 500,  # 增加校准样本数量以提高量化精度
    "qat_lr": 1e-5,           # QAT阶段的学习率
    "qat_epochs": 30,         # 增加QAT训练轮数
    "mixed_quantization": True,  # 启用混合量化策略
    "sensitive_layers": ["classifier.3"],  # 对分类器最后一层使用更高精度
}

# 剪枝配置
PRUNING = {
    "enabled": True,          # 是否启用剪枝
    "pruning_ratio": 0.2,     # 降低剪枝比例以减少精度损失
    "method": "l1_norm",      # 剪枝方法：l1_norm/l2_norm/importance
    "finetune_epochs": 20,    # 增加剪枝后微调轮数
    "global_pruning": True,   # 启用全局剪枝
    "progressive": True,      # 启用渐进式剪枝
    "initial_ratio": 0.1,    # 初始剪枝比例
    "prune_step": 0.05,       # 每次递增的剪枝比例
}

# 训练优化配置
TRAINING_OPTIMIZATION = {
    "mixed_precision": True,     # 是否使用混合精度训练
    "progressive_resizing": True,  # 是否使用渐进式分辨率训练
    "initial_size": 224,          # 初始分辨率
    "final_size": 448,            # 最终分辨率
    "knowledge_distillation": True,  # 是否使用知识蒸馏
    "teacher_model_path": None,   # 教师模型路径，None表示使用自身最佳模型
    "temperature": 3.0,          # 降低温度参数以提高蒸馏效果
    "distillation_weight": 0.7,   # 增加蒸馏权重
    "qat_with_distillation": True,  # 在QAT阶段也使用知识蒸馏
    "cosine_lr": True,            # 使用余弦退火学习率
}

# TFLite导出配置
TFLITE_EXPORT = {
    "enabled": True,           # 是否启用TFLite导出
    "optimization_level": 3,   # 优化级别：0(无优化)~3(最大优化)
    "target_ops": "TFLITE_BUILTINS",  # 目标运算符集：TFLITE_BUILTINS/TFLITE_BUILTINS,SELECT_TF_OPS
    "input_shape": [1, 3, 448, 448],  # 输入形状
    "inference_input_type": "float32",  # 推理输入类型
    "inference_output_type": "float32",  # 推理输出类型
    "enable_metadata": True,    # 是否添加元数据
    "use_gpu": True,            # 是否使用GPU加速
    "use_nnapi": True,          # 是否使用NNAPI(Android Neural Networks API)
    "recalibrate": True,        # 启用量化后重新校准
} 
