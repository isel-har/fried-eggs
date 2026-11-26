from ultralytics import YOLO
import argparse
import yaml
import os


def parse():

    parser = argparse.ArgumentParser(description="segmentation with yolo model")

    parser.add_argument(
        "--predict",
        "-p",
        action="store_true",
        help="enable inference",
    )
    
    parser.add_argument(
        "--model_name",
        "-m",
        type=str,
        default=None,
        help="yolo model version",
    )

    parser.add_argument(
        "--dataset",
        "-d",
        type=str,
        default="data.yaml",
        help="datasets for yolo model",
    )
    
    parser.add_argument(
        "--epochs",
        "-e",
        type=int,
        default=5,
        help="epochs",
    )

    parser.add_argument(
        "--append",
        "-a",
        action="store_true",
        help="append annotation"
    )
    
    parser.add_argument(
        "--workers",
        "-w",
        type=int,
        default=2,
        help="number of workers",
    )

    parser.add_argument(
        "--batch_size",
        "-b",
        type=int,
        default=8,
        help="batch size",
    )
    parser.add_argument(
        "--source",
        "-s",
        type=str,
        default="data/raw/train",
        help="input source for inference",
    )

    parser.add_argument(
        "--conf",
        "-c",
        type=float,
        default=0.5,
        help="confidence threshold"
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="save predicted labels"
    )

    parser.add_argument(
        "--patience",
        "-pt",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--weights",
        "-wt",
        type=str,
        default="D:/codes/yolov5/runs/segment/train/weights/best.pt",
    )

    parser.add_argument(
        "--save",
        "-sv",
        action="store_true",
    )
    args = parser.parse_args()
    return (
        args.predict,
        args.model_name,
        args.dataset,
        args.epochs,
        args.workers,
        args.batch_size,
        args.source,
        args.conf,
        args.output,
        args.patience,
        args.weights,
        args.append,
        args.save
    )

# 
def main():

    (
        predict,
        model_name,
        dataset,
        epochs,
        workers,
        batch_size,
        source,
        conf,
        output,
        patience,
        weights,
        append,
        save
    ) = parse()

    if not predict:
        model_weights = weights if model_name is None else model_name
        model = YOLO(model_weights)
        model.train(
            resume=True,
            data=dataset,
            task="segment",
            device="cpu",
            batch=batch_size,
            epochs=epochs,
            workers=workers,
            imgsz=640,
            patience=patience
        )
    else:

        model = YOLO(weights)
        config = None
        with open(dataset, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}

        classes_ = list(range(config['nc']))
        
        results = model.predict(
            source=source,
            conf=conf,
            show_boxes=True,
            save=save,
            classes=classes_,
            retina_masks=True
        )
        if output:
            os.makedirs(output, exist_ok=True)

            mode = "a" if append else "w"
            print("writing mode used :", mode)
            for result in results:

                img_name = os.path.splitext(os.path.basename(result.path))[0]
                txt_path = os.path.join(output, f"{img_name}.txt")

                with open(txt_path, mode) as f:

                    if result.masks is not None:
                        classes = result.boxes.cls.cpu().numpy()
                        segments = result.masks.xyn
                        
                        for cls, seg in zip(classes, segments):

                            if len(seg) == 0:
                                continue
                            
                            seg_str = " ".join([f"{coord:.6f}" for point in seg for coord in point])
                            # Write in standard YOLO format: class_id x1 y1 x2 y2 ...
                            f.write(f"{int(cls)} {seg_str}\n")
                            
                print(f"Saved annotations to {txt_path}")


if __name__ == '__main__':
    main()
