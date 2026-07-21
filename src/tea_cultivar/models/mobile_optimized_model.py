import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Large_Weights
import torchvision.models as models
import torch.quantization
from torch.quantization import QuantStub, DeQuantStub
from torch.ao.quantization.fuse_modules import fuse_modules
from torch.ao.quantization.qconfig import QConfig
from torch.ao.quantization.fake_quantize import FakeQuantize
from torch.ao.quantization.observer import MinMaxObserver, MovingAverageMinMaxObserver, HistogramObserver, PerChannelMinMaxObserver

class MobileOptimizedModel(nn.Module):
    """
    针对移动端优化的MobileNetV3模型
    支持量化感知训练和模型剪枝
    """
    def __init__(self, num_variety_classes, pretrained=True, qat_enabled=False):
        super(MobileOptimizedModel, self).__init__()
        
        # 基础模型加载
        weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        self.base_model = models.mobilenet_v3_large(weights=weights)
        
        # 优化模型结构：将MobileNetV3的最后一个inverted residual block的激活函数从h-swish修改为ReLU6
        # 这样做可以提高量化后的精度和推理速度
        for layer in self.base_model.features[-1].modules():
            if hasattr(layer, 'activation'):
                if isinstance(layer.activation, nn.Hardswish):
                    layer.activation = nn.ReLU6(inplace=True)
        
        # 提取特征维度
        self.feature_dim = 960
        
        # 重新定义分类器 - 与原始模型保持一致，直接从特征层映射到输出类别
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, num_variety_classes)
        )
        
        # 存储敏感层名称，用于混合量化
        self.sensitive_layers = []
        
        # 量化支持
        self.qat_enabled = qat_enabled
        if self.qat_enabled:
            self.quant = QuantStub()
            self.dequant = DeQuantStub()
        
    def forward(self, x):
        # 量化输入
        if hasattr(self, 'quant') and self.qat_enabled:
            x = self.quant(x)
            
        # 提取特征 - 使用features部分而不是整个base_model
        features = self.base_model.features(x)
        # 平均池化
        features = self.base_model.avgpool(features)
        # 展平特征
        features = torch.flatten(features, 1)
        
        # 分类
        logits = self.classifier(features)
        
        # 反量化输出
        if hasattr(self, 'dequant') and self.qat_enabled:
            logits = self.dequant(logits)
            
        return logits
    
    def fuse_model(self):
        """
        融合模型中的Conv+BN+ReLU模块，提高推理速度
        """
        # 融合主干网络中的模块
        for i in range(len(self.base_model.features)):
            if hasattr(self.base_model.features[i], "conv"):
                # 针对不同类型的block进行不同的融合
                if hasattr(self.base_model.features[i], "bn"):
                    # Conv + BN + ReLU 模块
                    if hasattr(self.base_model.features[i], "activation") and isinstance(self.base_model.features[i].activation, (nn.ReLU, nn.ReLU6)):
                        fuse_modules(self.base_model.features[i], ["conv", "bn", "activation"], inplace=True)
                    else:
                        fuse_modules(self.base_model.features[i], ["conv", "bn"], inplace=True)
        
        # 暂时跳过分类器中的层融合，因为PyTorch目前不支持Linear和ReLU6的直接融合
        # 注释掉导致错误的融合代码
        # for i in range(len(self.classifier) - 1):
        #     if isinstance(self.classifier[i], nn.Linear) and isinstance(self.classifier[i+1], (nn.ReLU, nn.ReLU6)):
        #         fuse_modules(self.classifier, [str(i), str(i+1)], inplace=True)
                                
    def prepare_for_qat(self, per_channel=True, sensitive_layers=None):
        """
        为量化感知训练准备模型
        
        Args:
            per_channel: 是否使用通道级量化
            sensitive_layers: 敏感层列表，这些层将使用更精确的量化或保持为浮点
        """
        if not self.qat_enabled:
            self.qat_enabled = True
            self.quant = QuantStub()
            self.dequant = DeQuantStub()
        
        # 存储敏感层
        self.sensitive_layers = sensitive_layers or []
            
        # 融合模型
        self.fuse_model()
        
        # 选择合适的观察器
        if per_channel:
            # 通道级权重观察器 - 提高量化精度
            weight_observer = PerChannelMinMaxObserver
            weight_qscheme = torch.per_channel_symmetric
        else:
            # 张量级权重观察器
            weight_observer = MinMaxObserver
            weight_qscheme = torch.per_tensor_symmetric
        
        # 激活值观察器 - 使用移动平均以获得更稳定的统计
        activation_observer = MovingAverageMinMaxObserver
        
        # 定义量化配置
        activation_fake_quant = FakeQuantize.with_args(
            observer=activation_observer,
            quant_min=0,
            quant_max=255,
            dtype=torch.quint8,
            qscheme=torch.per_tensor_affine,
            reduce_range=False
        )
        
        weight_fake_quant = FakeQuantize.with_args(
            observer=weight_observer,
            quant_min=-128,
            quant_max=127,
            dtype=torch.qint8,
            qscheme=weight_qscheme,
            reduce_range=False
        )
        
        # 默认QConfig - 用于大多数层
        self.qconfig = QConfig(
            activation=activation_fake_quant,
            weight=weight_fake_quant
        )
        
        # 准备QAT
        torch.quantization.prepare_qat(self, inplace=True)
        
        # 为敏感层设置特殊配置（如果有）
        if self.sensitive_layers:
            self._set_sensitive_layer_qconfig()
    
    def _set_sensitive_layer_qconfig(self):
        """为敏感层设置特殊的量化配置"""
        # 使用直方图观察器以获得更好的范围估计
        sensitive_activation_fake_quant = FakeQuantize.with_args(
            observer=HistogramObserver,
            quant_min=0,
            quant_max=255,
            dtype=torch.quint8,
            qscheme=torch.per_tensor_affine,
            reduce_range=False
        )
        
        # 对于重要层权重使用通道级量化
        sensitive_weight_fake_quant = FakeQuantize.with_args(
            observer=PerChannelMinMaxObserver,
            quant_min=-128,
            quant_max=127,
            dtype=torch.qint8,
            qscheme=torch.per_channel_symmetric,
            reduce_range=False
        )
        
        # 敏感层的QConfig
        sensitive_qconfig = QConfig(
            activation=sensitive_activation_fake_quant,
            weight=sensitive_weight_fake_quant
        )
        
        # 遍历模型找到敏感层并设置配置
        for name, module in self.named_modules():
            if any(layer_name in name for layer_name in self.sensitive_layers):
                if hasattr(module, 'qconfig'):
                    module.qconfig = sensitive_qconfig
        
    def convert_to_quantized(self, mixed_quantization=False, symmetric_quant=False):
        """
        将模型转换为量化模型
        
        Args:
            mixed_quantization: 是否使用混合量化策略，对敏感层保持更高精度
            symmetric_quant: 是否使用对称量化，可以提高精度但可能增加复杂性
        """
        if not self.qat_enabled:
            raise ValueError("模型未经过量化感知训练，无法转换为量化模型")
        
        # 保存原始状态，用于混合量化
        original_states = {}
        if mixed_quantization and self.sensitive_layers:
            for name, module in self.named_modules():
                if any(layer_name in name for layer_name in self.sensitive_layers):
                    if hasattr(module, 'weight'):
                        original_states[name] = {
                            'weight': module.weight.detach().clone()
                        }
                        if hasattr(module, 'bias') and module.bias is not None:
                            original_states[name]['bias'] = module.bias.detach().clone()
        
        # 如果启用对称量化，在转换前修改量化配置
        if symmetric_quant:
            # 尝试修改已经准备好QAT的模块的量化参数
            # 这必须在转换前完成
            try:
                # 更安全的方式：直接修改qconfig而不是模块实例
                from torch.ao.quantization.qconfig import QConfig
                from torch.ao.quantization.fake_quantize import FakeQuantize
                
                # 创建新的对称量化配置
                symmetric_activation_fake_quant = FakeQuantize.with_args(
                    observer=MovingAverageMinMaxObserver,
                    quant_min=-128,
                    quant_max=127,
                    dtype=torch.qint8,
                    qscheme=torch.per_tensor_symmetric,
                    reduce_range=False
                )
                
                # 应用到模型
                for name, module in self.named_modules():
                    if hasattr(module, 'qconfig') and module.qconfig is not None:
                        # 只修改激活值量化配置，保持权重量化不变
                        module.qconfig = QConfig(
                            activation=symmetric_activation_fake_quant,
                            weight=module.qconfig.weight
                        )
            except Exception as e:
                print(f"应用对称量化时出错: {e}")
                # 继续执行，不中断转换过程
        
        # 转换为量化模型
        torch.quantization.convert(self, inplace=True)
        
        # 如果使用混合量化，恢复敏感层的浮点参数
        if mixed_quantization and self.sensitive_layers and original_states:
            for name, module in self.named_modules():
                if name in original_states:
                    # 这些层将保持为浮点数，但周围的层仍然是量化的
                    if hasattr(module, 'weight'):
                        # 直接使用assign而不是创建nn.Parameter
                        module.weight.data.copy_(original_states[name]['weight'])
                        if hasattr(module, 'bias') and module.bias is not None and 'bias' in original_states[name]:
                            module.bias.data.copy_(original_states[name]['bias'])
        
        return self
    
    def calibrate_model(self, data_loader, device='cpu', num_samples=100):
        """
        校准量化模型以提高精度
        
        Args:
            data_loader: 用于校准的数据加载器
            device: 运行设备
            num_samples: 使用的样本数量
        """
        self.eval()
        self.to(device)
        
        # 收集激活统计信息
        with torch.no_grad():
            for i, batch in enumerate(data_loader):
                if i >= num_samples:
                    break
                images = batch['image'].to(device)
                _ = self(images)  # 前向传播收集统计数据
        
        return self
        
    def get_name(self):
        return "mobilenet_v3_large_optimized" 