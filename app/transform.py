from torchvision import models, transforms

def get_transform(config):
    return transforms.Compose([
        transforms.Resize((config.RESNET_INPUT_SIZE, config.RESNET_INPUT_SIZE)),
        transforms.ToTensor(),  # PIL / np.uint8 [0,255] -> torch.float32 [0,1], shape: [C,H,W]
        transforms.Normalize(
            mean=config.CROP_TRAIN_MEAN,
            std=config.CROP_TRAIN_STD,
        ),
    ])