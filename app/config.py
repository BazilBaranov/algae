from omegaconf import OmegaConf, DictConfig

config = OmegaConf.create()

config.num_classes = 6
config.class_names = ['m_bangladeshica', 'm_ceylanica', 'm_furtiva', 'm_guttata', 'm_neoperonoides', 'm_peronoides']
config.RESNET_INPUT_SIZE = 224

config.yolo_weights = "weights/yolo.pt"
config.resnet_weights = "weights/resnet.pth"

config.CROP_TRAIN_MEAN = [0.3769521117210388, 0.3769521117210388, 0.3769521117210388]
config.CROP_TRAIN_STD  = [0.16150382161140442, 0.16150382161140442, 0.16150382161140442]

config.IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]

