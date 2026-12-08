import torch
from torch import nn
from torchvision import models


class MobileNetV2Model(nn.Module):
    def __init__(self, num_classes: int = 7, pretrained: bool = True):
        super().__init__()
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        self.model = models.mobilenet_v2(weights=weights)
        classifier_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(classifier_features, num_classes)

    def set_feature_extractor_trainable(self, trainable: bool) -> None:
        for parameter in self.model.features.parameters():
            parameter.requires_grad = trainable
        for parameter in self.model.classifier.parameters():
            parameter.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)