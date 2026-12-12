import shutil
from pathlib import Path
import sys


root = Path(sys.argv[1])

src_root = root.parent / "raw" / "train"

train, val = root / "train", root / "val"


for dir in train.iterdir():

    images_file = next(dir.iterdir())
    print(images_file)

    with open(images_file, 'r') as file:
        imgs = file.readlines()
        # print(imgs)
        for img in imgs:
            img_src = src_root / img.rstrip("\n")
            shutil.copy(img_src, train / dir.name)           


for dir in val.iterdir():

    images_file = next(dir.iterdir())

    with open(images_file, 'r') as file:
        imgs = file.readlines()

        for img in imgs:
            img_src = src_root / img.rstrip("\n")
            shutil.copy(img_src, val / dir.name)







