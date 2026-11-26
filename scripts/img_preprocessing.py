from img_utility import (
    augmentation,
    split,
    save_extracted_masks,
    crop_resize_images,
    save_ingredients,


    save_extracted_masks_test,
    crop_resize_test,
    save_ingredients_test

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

    source = os.path.join(src)

    print(f"operation {op} , source dir {str(source)}")

    if op == 'train':
        augmentation(source, augs)
        split(source, os.path.join("data", "split"), val_size)
        source = os.path.join("data", "split")

        if crop:
            crop_resize_images(
                source,
                os.path.join("data", op, "crops"),
                w,
                h,
                model,
                plate,
                0.60
            )

        if save_mask:
            save_extracted_masks(
                source,
                os.path.join("data", op, "masks"),
                model,
                ingredients,
                mask_conf
            )
        if ing:
            save_ingredients(
                model,
                source,
                os.path.join("data", op, "ingredients"),
                ingredients,
                0.60
            )

    else:
        dst = os.path.join("data", "test")
        crop_resize_test(source, dst, w, h, model, plate, 0.6)
        save_extracted_masks_test(source, dst, model, ingredients, 0.6)
        save_ingredients_test(model, source, dst, ingredients)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(str(e))
