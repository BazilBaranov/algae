import inference
from pathlib import Path

if __name__ == "__main__":
    input_dir = Path("data/test_images")
    output_dir = Path("output")

    results = inference.run_inference_on_dataset(input_dir, output_dir)

    for item in results:
        print(
            {
                "image_path": item["image_path"],
                "pred_class": item["pred_class"],
                "pred_conf": item["pred_conf"],
                "num_boxes": item["num_boxes"],
            }
        )