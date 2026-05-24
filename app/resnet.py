from torchvision.models import resnet50
import torch
from torch import nn

def get_resnet_model(config):
    model = resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, config.num_classes)

    state_dict = torch.load(config.resnet_weights, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    return model