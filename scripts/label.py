# from torchvision.datasets import ImageFolder
# from shapely.geometry import Polygon
# from itertools import combinations
# from PIL import Image
from pathlib import Path
import argparse
import shutil

class_map = {
    'broken_yolk' : '3',
    'overcooked_turned': '1',
    'undercooked': '5'
}


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        "-src",
        default="data/raw/train"
    )
    parser.add_argument(
        "--dest",
        "-dst",
        default="data/labeled"
    )

    parser.add_argument(
        "--eggs_quality",
        "-eq",
        type=str,
        default="data/eggs_qualities/train",
        help="dest to save labeled images",
    )

    parser.add_argument(
        "--segmentation",
        "-seg",
        type=str,
        default="data/seg_data/labeled",
        help="source is the train images to label",
    )

    args = parser.parse_args()

    return (
        args.eggs_quality,
        args.segmentation,
        args.source,
        args.dest
    )

def copy_imgs(src, raw_src:Path, dst:Path):

    dst.mkdir(exist_ok=True, parents=True)

    if isinstance(src, Path):
        with open(src / "images.txt", 'r') as file:
            imgs = file.readlines()
            for img in imgs:
                img = img.rstrip()
                shutil.copy(raw_src / img, dst)

    if isinstance(src, list):
        if len(src) == 0: return
        for item in src:
            shutil.copy(raw_src / item, dst)


def class_counter(src, seg_src, condition, label):

    imgs_path  = []

    with open(src / "images.txt", 'r') as file:
        imgs = file.readlines()
        for img in imgs:
            img = img.rstrip()
            counter = 0
            with open(seg_src / img.replace(".jpg", ".txt"), 'r') as afile:
                lines  = afile.readlines()
                for line in lines:
                    if line.split()[0] == label:
                        counter += 1

            if condition(counter):
                imgs_path.append(img)
            
    return imgs_path


def check_ingredients(imgs : list, seg):

    missing_ing_imgs = []
    for img in imgs:

        parsely = 0
        bacons = 0
        with open(f"{seg}/{img.replace('.jpg', '.txt')}", 'r') as f:

            lines = f.readlines()

            for line in lines:
                ing = line.split()[0]
                if ing == '1':
                    parsely += 1
                elif ing == '2':
                    bacons += 1

        if bacons == 0 or parsely == 0:
            missing_ing_imgs.append(img)

    return missing_ing_imgs


def seprate_pieces(imgs, seg):

    img_mv = []
    for img in imgs:

        pieces = 0
        
        with open(f'{seg}/{img.replace('.jpg', '.txt')}', 'r') as f:
            lines = f.readlines()
            for line in lines:
                if line.split()[0] == '0':
                    pieces += 1

        if pieces >= 2:
            img_mv.append(img)

    return img_mv


    
def main():

    eq, seg, src, dst = parse_args()

    cook_folder = Path(eq)
    raw_folder  = Path(src)
    seg_folder  = Path(seg) 

    if not cook_folder.exists() or not raw_folder.exists():
        raise Exception("cooking class folder not exist")


    dst_cls_folder = Path(dst)
    dst_cls_folder.mkdir(exist_ok=True, parents=True)

    for item in cook_folder.iterdir():
        cls = item.name
        if cls in class_map:
            copy_imgs(item.absolute(), raw_folder, dst_cls_folder / class_map[cls])
        else:
            two_yolks = class_counter(item.absolute(), seg_folder, lambda x:x == 2, '0')
            four_yolks = class_counter(item.absolute(), seg_folder, lambda x: x == 4, '0')
            tree_yolks = class_counter(item.absolute(), seg_folder, lambda x: x == 3, '0')
            copy_imgs(two_yolks, raw_folder, dst_cls_folder / '2')
            copy_imgs(four_yolks, raw_folder, dst_cls_folder / '4')
            copy_imgs(tree_yolks, raw_folder, dst_cls_folder / '0')

            


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(str(e))

