import torch
from torch import nn
from age_model.age_groups import NUM_AGE_CLASSES


class AgeEstimationModel(nn.Module):
    """
    Age Group Classification model.
    Architecture: ArcFace iResNet50 backbone → BatchNorm → Dropout → Linear(512 → 8 classes)
    Output: 8-class logits (one per age group)
    """
    def __init__(self,
                 backbone_name: str = "arcface",
                 pretrained: bool = True,
                 dropout_prob: float = 0.5):
        super(AgeEstimationModel, self).__init__()
        self.backbone_name = backbone_name

        if backbone_name == "arcface":
            from age_model.models.backbones.iresnet import iresnet50
            self.backbone = iresnet50(pretrained=pretrained)
            self.in_features = 512
        else:
            import timm
            self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
            self.in_features = self.backbone.num_features

        self.pool = nn.AdaptiveAvgPool2d(1)

        # Classification head: 512 → 8 age group classes
        self.head = nn.Sequential(
            nn.BatchNorm1d(self.in_features),
            nn.Dropout(p=dropout_prob),
            nn.Linear(self.in_features, NUM_AGE_CLASSES)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)

        # Apply global pooling if output is a 4D spatial feature map (B, C, H, W)
        if len(features.shape) == 4:
            features = self.pool(features)
            features = torch.flatten(features, 1)

        # Returns raw logits — (B, 8)
        return self.head(features)
