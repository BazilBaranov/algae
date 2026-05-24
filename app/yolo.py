from ultralytics import YOLO

def get_yolo_model(config):
    model = YOLO(config.yolo_weights)
    return model