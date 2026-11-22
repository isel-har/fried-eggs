from src.img_utility import (
    augmentation,
    split,
    save_extracted_masks,
    crop_resize_images,
    save_ingredients
)

from ultralytics import YOLO
import argparse
import yaml
import os


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_yaml",
        "-dy",
        default="data.yaml"
    )

    parser.add_argument(
        "--width",
        "-w",
        type=int,
        default=1024
    )

    parser.add_argument(
        "--height",
        "-ht",
        type=int,
        default=768
    )

    parser.add_argument(
        "--source",
        "-s",
        type=str,
        default="data/labeled/"
    )

    # parser.add_argument(
    #     "--dest",
    #     "-d",
    #     type=str,
    #     default="data/crop/"
    # )
    parser.add_argument(
        "--save_ing",
        "-si",
        action="store_true"
        # type=str,
        # default="data/crop/"
    )
    parser.add_argument(
        "--weights",
        "-wt",
        default="D:/codes/yolov5/runs/segment/train/weights/best.pt"
    )

    parser.add_argument(
        "--mask-conf",
        "-mc",
        type=float,
        default=0.5
    )

    parser.add_argument(
        "--val_size",
        "-v",
        type=float,
        default=0.0,
        choices=(0.1 , 0.15, 0.20, 0.25)
    )

    parser.add_argument(
        "--operation",
        "-o",
        type=str,
        default='train',
        choices=("test", "train")
    )

    parser.add_argument(
        "--augs",
        "-a",
        default=[],
        action='append',
        help="transformation options\nrotation\nblur\ncontrast\nscaling\nillumination\nprojective"
    )

    parser.add_argument(
        "--save-mask",
        "-svm",
        action="store_true"
    )

    parser.add_argument(
        "--crop",
        "-crp",
        action="store_true"
    )

    args = parser.parse_args()
    return (
        args.data_yaml,
        args.source,
        args.save_ing,
        args.width,
        args.height,
        args.augs,
        args.weights,
        args.val_size,
        args.operation,
        args.mask_conf,
        args.crop,
        args.save_mask
    )


def main():

    (
        data_y,
        src,
        ing,
        w,
        h,
        augs,
        weights,
        val_size,
        op,
        mask_conf,
        crop,
        save_mask
    ) = parse_args()

    config = None
    with open(data_y, 'r', encoding='utf-8') as file:
        config = yaml.safe_load(file) or {}

    names = config["names"]
    ingredients = [cls for cls, name in names.items() if name != 'plate']
    plate = [cls for cls, name in names.items() if name == 'plate']
    model = YOLO(weights)

    augmentation(src, augs)

    split(src, os.path.join("data", "split"), val_size)

    if crop:
        crop_resize_images(
            os.path.join("data", "split"),
            os.path.join("data", "crops"),
            w,
            h,
            model,
            plate,
            0.60
        )

    if save_mask:
        save_extracted_masks(
            os.path.join("data", "split"),
            os.path.join("data", "masks"),
            model,
            ingredients,
            mask_conf
        )
    if ing:
        save_ingredients(
            model,
            os.path.join("data", "split"),
            os.path.join("data", "ingredients"),
            ingredients
        )



if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(str(e))
