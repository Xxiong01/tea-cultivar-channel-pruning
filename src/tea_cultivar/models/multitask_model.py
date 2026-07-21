import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F
from torch.hub import load_state_dict_from_url
from torchvision.models import ResNet50_Weights, ViT_B_16_Weights, ConvNeXt_Tiny_Weights, EfficientNet_B3_Weights, MobileNet_V3_Large_Weights

class MultitaskModel(nn.Module):
    def __init__(self, backbone_name, num_variety_classes, num_side_classes, feature_dim=None, pretrained=True):
        super(MultitaskModel, self).__init__()
        
        # 特征提取器（骨干网络）
        self.backbone_name = backbone_name
        
        # 定义每个模型的实际特征维度
        feature_dimensions = {
            "resnet50": 2048,
            "vit_b_16": 768,
            "convnext_tiny": 768,
            "efficientnet_b3": 1536,
            "mobilenet_v3_large": 960
        }
        
        # 获取当前模型的实际特征维度
        if backbone_name not in feature_dimensions:
            raise NotImplementedError(f"不支持的骨干网络：{backbone_name}")
        
        self.feature_dim = feature_dimensions[backbone_name]
        
        # 为所有模型添加默认大小属性，避免导出错误
        self.vit_default_size = 224  # ViT的默认输入大小
        self.target_image_size = 448  # 我们的目标输入大小
        
        # 初始化骨干网络
        if backbone_name == "resnet50":
            weights = ResNet50_Weights.DEFAULT if pretrained else None
            self.backbone = models.resnet50(weights=weights)
            # 移除最后的全连接层
            self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
            
        elif backbone_name == "vit_b_16":
            weights = ViT_B_16_Weights.DEFAULT if pretrained else None
            # 创建完整模型，使用默认图像大小加载预训练权重
            self.backbone = models.vit_b_16(weights=weights)
            # 替换头部为Identity
            self.backbone.heads = nn.Identity()
            print(f"ViT模型加载完成，将自动处理{self.target_image_size}x{self.target_image_size}输入")
            
        elif backbone_name == "convnext_tiny":
            weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            self.backbone = models.convnext_tiny(weights=weights)
            # 移除最后的分类头
            self.backbone.classifier = nn.Identity()
            
        elif backbone_name == "efficientnet_b3":
            weights = EfficientNet_B3_Weights.DEFAULT if pretrained else None
            self.backbone = models.efficientnet_b3(weights=weights)
            # 移除最后的分类头
            self.backbone.classifier = nn.Identity()
            
        elif backbone_name == "mobilenet_v3_large":
            weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            self.backbone = models.mobilenet_v3_large(weights=weights)
            # 移除分类层
            self.backbone.classifier = nn.Identity()
            
        # 创建单一分类头，只区分品种，不区分正反面
        self.classifier = nn.Linear(self.feature_dim, num_variety_classes)
        
        # 记录分类头输入维度（用于调试）
        print(f"模型 {backbone_name} 使用原生特征维度: {self.feature_dim}")
        print(f"总分类数: {num_variety_classes} (品种数，不区分正反面)")
        
    def forward(self, x):
        # 提取特征
        if self.backbone_name == "vit_b_16":
            # ViT模型默认需要224x224的输入
            # 如果输入是448x448，我们先将其缩放到224x224再输入模型
            _, _, h, w = x.shape
            if h != self.vit_default_size or w != self.vit_default_size:
                # 缩放到ViT的默认输入大小
                x_resized = F.interpolate(x, size=(self.vit_default_size, self.vit_default_size), 
                                          mode='bilinear', align_corners=False)
                features = self.backbone(x_resized)
            else:
                features = self.backbone(x)
        else:
            features = self.backbone(x)
        
        # 针对不同模型特定的后处理，避免使用动态控制流
        # 不使用if features.dim() > 2条件判断，直接根据backbone类型处理
        if self.backbone_name == "resnet50":
            features = torch.flatten(features, 1)
        elif self.backbone_name == "vit_b_16":
            # ViT直接输出特征，不需要额外处理
            pass
        elif self.backbone_name in ["convnext_tiny", "efficientnet_b3", "mobilenet_v3_large"]:
            # 移除动态条件检查，直接展平特征
            # 对于这些模型，我们总是进行展平，避免使用动态条件
            features = torch.flatten(features, 1)
        
        # 通过单一分类头
        logits = self.classifier(features)
        
        return logits
        
    def get_name(self):
        return self.backbone_name 