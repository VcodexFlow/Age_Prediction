import os
import urllib.request
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from typing import List

__all__ = ['iresnet18', 'iresnet34', 'iresnet50', 'iresnet100', 'iresnet200']

using_ckpt = False
WEIGHTS_URL = "https://huggingface.co/AIRI-Institute/StyleFeatureEditor/resolve/main/pretrained_models/iresnet50-7f187506.pth"

def conv3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> nn.Conv2d:
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes,
                     out_planes,
                     kernel_size=3,
                     stride=stride,
                     padding=dilation,
                     groups=groups,
                     bias=False,
                     dilation=dilation)


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """1x1 convolution"""
    return nn.Conv2d(in_planes,
                     out_planes,
                     kernel_size=1,
                     stride=stride,
                     bias=False)


class IBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: nn.Module = None,
                 groups: int = 1, base_width: int = 64, dilation: int = 1):
        super(IBasicBlock, self).__init__()
        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        self.bn1 = nn.BatchNorm2d(inplanes, eps=1e-05)
        self.conv1 = conv3x3(inplanes, planes)
        self.bn2 = nn.BatchNorm2d(planes, eps=1e-05)
        self.prelu = nn.PReLU(planes)
        self.conv2 = conv3x3(planes, planes, stride)
        self.bn3 = nn.BatchNorm2d(planes, eps=1e-05)
        self.downsample = downsample
        self.stride = stride

    def forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.bn1(x)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.prelu(out)
        out = self.conv2(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and using_ckpt:
            return checkpoint(self.forward_impl, x, use_reentrant=False)
        else:
            return self.forward_impl(x)


class IResNet(nn.Module):
    fc_scale = 7 * 7

    def __init__(self,
                 block: nn.Module, layers: List[int], dropout: float = 0.0, num_features: int = 512, 
                 zero_init_residual: bool = False, groups: int = 1, width_per_group: int = 64, 
                 replace_stride_with_dilation: List[bool] = None, fp16: bool = False):
        super(IResNet, self).__init__()
        self.fp16 = fp16
        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation should be None "
                             "or a 3-element tuple, got {}".format(replace_stride_with_dilation))
        self.groups = groups
        self.base_width = width_per_group
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.inplanes, eps=1e-05)
        self.prelu = nn.PReLU(self.inplanes)
        self.layer1 = self._make_layer(block, 64, layers[0], stride=2)
        self.layer2 = self._make_layer(block,
                                       128,
                                       layers[1],
                                       stride=2,
                                       dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block,
                                       256,
                                       layers[2],
                                       stride=2,
                                       dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block,
                                       512,
                                       layers[3],
                                       stride=2,
                                       dilate=replace_stride_with_dilation[2])
        self.bn2 = nn.BatchNorm2d(512 * block.expansion, eps=1e-05)
        self.dropout = nn.Dropout(p=dropout, inplace=True)
        self.fc = nn.Linear(512 * block.expansion * self.fc_scale, num_features)
        self.features = nn.BatchNorm1d(num_features, eps=1e-05)
        nn.init.constant_(self.features.weight, 1.0)
        self.features.weight.requires_grad = False

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0, 0.1)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, IBasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block: nn.Module, planes: int, blocks: int, stride: int = 1, dilate: bool = False) -> nn.Sequential:
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion, eps=1e-05),
            )
        layers = []
        layers.append(
            block(self.inplanes, planes, stride, downsample, self.groups,
                  self.base_width, previous_dilation))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(
                block(self.inplanes,
                      planes,
                      groups=self.groups,
                      base_width=self.base_width,
                      dilation=self.dilation))

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Wrap everything in amp autocast if fp16 is enabled
        # In modern PyTorch, torch.cuda.amp.autocast is replaced by torch.autocast
        with torch.autocast(device_type="cuda", enabled=self.fp16):
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.prelu(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = self.bn2(x)
            x = torch.flatten(x, 1)
            x = self.dropout(x)
        
        # FC and BatchNorm evaluation
        x = self.fc(x.float() if self.fp16 else x)
        x = self.features(x)
        return x


def _iresnet(arch: str, block: nn.Module, layers: List[int], pretrained: bool, progress: bool, **kwargs) -> IResNet:
    model = IResNet(block, layers, **kwargs)
    if pretrained:
        # Load weights automatically
        load_pretrained_weights(model)
    return model


def load_pretrained_weights(model: nn.Module, cache_dir: str = "checkpoints"):
    """
    Downloads and loads the pretrained ArcFace weights into the iresnet50 model.
    """
    os.makedirs(cache_dir, exist_ok=True)
    weight_path = os.path.join(cache_dir, "iresnet50_arcface.pth")
    
    if not os.path.exists(weight_path):
        print(f"Downloading pretrained ArcFace iResNet50 weights from {WEIGHTS_URL}...")
        # Download with a custom user agent to prevent blocks
        opener = urllib.request.build_opener()
        opener.addheaders = [('User-Agent', 'Mozilla/5.0')]
        urllib.request.install_opener(opener)
        urllib.request.urlretrieve(WEIGHTS_URL, weight_path)
        print("Download complete.")
        
    print(f"Loading pretrained weights from {weight_path}...")
    
    # Load state dict
    state_dict = torch.load(weight_path, map_location="cpu", weights_only=False)
    
    # In some checkpoints, the weights might be inside a key like 'state_dict' or 'model'
    if "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    elif "model" in state_dict:
        state_dict = state_dict["model"]
        
    # Strip prefix like 'backbone.' or 'module.backbone.' if present
    clean_state_dict = {}
    for k, v in state_dict.items():
        name = k
        if name.startswith("module.backbone."):
            name = name[16:]
        elif name.startswith("backbone."):
            name = name[9:]
        elif name.startswith("module."):
            name = name[7:]
        clean_state_dict[name] = v
        
    # Filter state dict keys to match current model
    model_state = model.state_dict()
    matched_state = {k: v for k, v in clean_state_dict.items() if k in model_state and v.size() == model_state[k].size()}
    
    missing = set(model_state.keys()) - set(matched_state.keys())
    unexpected = set(clean_state_dict.keys()) - set(model_state.keys())
    
    if missing:
        print(f"Warning: Missing keys in state dict: {missing}")
    if unexpected:
        print(f"Warning: Unexpected keys in state dict: {unexpected}")
        
    model.load_state_dict(matched_state, strict=False)
    print("Pretrained weights loaded successfully.")


def iresnet18(pretrained: bool = False, progress: bool = True, **kwargs) -> IResNet:
    return _iresnet('iresnet18', IBasicBlock, [2, 2, 2, 2], pretrained, progress, **kwargs)


def iresnet34(pretrained: bool = False, progress: bool = True, **kwargs) -> IResNet:
    return _iresnet('iresnet34', IBasicBlock, [3, 4, 6, 3], pretrained, progress, **kwargs)


def iresnet50(pretrained: bool = False, progress: bool = True, **kwargs) -> IResNet:
    return _iresnet('iresnet50', IBasicBlock, [3, 4, 14, 3], pretrained, progress, **kwargs)


def iresnet100(pretrained: bool = False, progress: bool = True, **kwargs) -> IResNet:
    return _iresnet('iresnet100', IBasicBlock, [3, 13, 30, 3], pretrained, progress, **kwargs)


def iresnet200(pretrained: bool = False, progress: bool = True, **kwargs) -> IResNet:
    return _iresnet('iresnet200', IBasicBlock, [6, 26, 60, 6], pretrained, progress, **kwargs)
