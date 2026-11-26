from sklearn.model_selection import train_test_split
from torchvision.transforms import v2
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

def resize(img, width, height):

    pil_img = Image.fromarray(img)
    resized_pil = pil_img.resize((width, height), resample=Image.Resampling.LANCZOS)
    return resized_pil


def split(src, dst, val_size):

    if val_size == 0:
        return

    src_root = Path(src) # data/labeled

    train_root = Path(dst)/ "train"
    val_root = Path(dst)/ "val"

    imgs = []
    for dir in src_root.iterdir():
        (train_root / dir.name).mkdir(exist_ok=True, parents=True)
        (val_root / dir.name).mkdir(exist_ok=True, parents=True)

        for img in dir.iterdir():
            if img.is_file():
                imgs.append((img, dir.name))


    labels = [label for _, label in imgs]
    train, val = train_test_split(
        imgs,
        test_size=val_size,
        stratify=labels,
        random_state=42
    )

    for img, label in train:
        img_pil = Image.open(img.absolute())
        img_pil.save((train_root / label / img.name))

    for img, label in val:
        img_pil = Image.open(img.absolute())
        img_pil.save((val_root / label / img.name))



def crop_resize(
    img,
    model,
    width,
    height,
    conf,
    classes
):

    crop = None
    img = cv2.imread(img)
    h, w = img.shape[:2]

    res = model.predict(source=img, conf=conf, classes=classes,
                        retina_masks=True, save=False, verbose=False)[0]

    if res.masks is None:
        return None

    poly = res.masks.xy[0]  # or select the plate by class as above
    if len(poly) < 3:
        return

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [poly.astype(np.int32)], 255)

    # Fill holes left by food sitting on the plate
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [hull], 255)

    x, y, bw, bh = cv2.boundingRect(mask)
    masked = cv2.bitwise_and(img, img, mask=mask)
    crop = cv2.cvtColor(masked[y:y+bh, x:x+bw], cv2.COLOR_BGR2RGB)
    crop = resize(crop, width, height)
    return crop



def crop_resize_images(
    src,
    dst,
    width,
    height,
    model,
    classes,
    conf
):
    # if mode == 'train':
    train_src = Path(src) / "train"
    val_src = Path(src) / "val"

    train_dst = Path(dst) / "train"
    val_dst   = Path(dst) / "val"

    train_dst.mkdir(exist_ok=True, parents=True)
    val_dst.mkdir(exist_ok=True, parents=True)

    for dir in train_src.iterdir():
        (train_dst / dir.name).mkdir(exist_ok=True, parents=True)

    for dir in val_src.iterdir():
        (val_dst / dir.name).mkdir(exist_ok=True, parents=True)


    for dir in train_src.iterdir():
        for img in dir.iterdir():
            resized_crop = crop_resize(img, model, width, height, conf, classes)
            if resized_crop:
                resized_crop.save(train_dst / dir.name / img.name)

    for dir in val_src.iterdir():
        for img in dir.iterdir():
            resized_crop = crop_resize(img, model, width, height, conf, classes)
            if resized_crop:
                resized_crop.save(val_dst / dir.name / img.name)

def transformations():
    return {
        "rotation": v2.RandomRotation(degrees=(24, 66)),
        "blur": v2.GaussianBlur(kernel_size=(9, 15), sigma=(3, 10)),
        "contrast": v2.RandomAutocontrast(p=1),
        "scaling": v2.RandomResizedCrop((224, 224)),
        "illumination": v2.ColorJitter(brightness=0.5, contrast=0.5),
        "projective": v2.RandomPerspective(distortion_scale=0.6, p=1.0),
    }


def augmentation(src, augs):

    if len(augs) == 0:
        return

    src = Path(src)
    layers = transformations()

    for item in src.iterdir():

        if not item.is_dir():
            continue

        for img in item.iterdir():

            if img.suffix.lower() not in {".jpg", ".jpeg"}:
                continue

            with Image.open(img) as image:
                image = image.convert("RGB")

                for aug in augs:

                    aug_ins = layers.get(aug.lower())

                    if aug_ins is None:
                        print(f"Unknown augmentation: {aug}")
                        continue

                    transformed = aug_ins(image)

                    img_aug_name = img.with_name(
                        f"{img.stem}_{aug.lower()}.png"
                    )

                    transformed.save(img_aug_name)



def extract_masks(
    model,
    img,
    classes,
    conf
):
    res = model.predict(
        source=img,
        conf=conf,
        retina_masks=True,
        classes=classes,
        save=False,
        verbose=False
    )[0]

    merged_masks = []

    masks = {}
    for cls in classes:
        masks[cls] = []

    if res.masks is not None:

        for i, poly in enumerate(res.masks.xy):

            cls_idx = int(res.boxes.cls[i])
            if cls_idx not in masks:
                continue

            mask = np.zeros(res.orig_shape, dtype=np.uint8)
            cv2.fillPoly(mask, [poly.astype(np.int32)], 255)
            masks[cls_idx].append(mask)


    merged_masks = []
    for _, masks_list in masks.items():
        merged = np.zeros(res.orig_shape, dtype=np.uint8)
        for mask in masks_list:
            merged = cv2.bitwise_or(merged, mask)
        merged_masks.append(merged)

    return np.array(merged_masks)



def save_masks(img, dst,  model, classes, conf):

    merged_maskes = extract_masks(
        model,
        img,
        classes,
        conf
    )

    mask_root = dst / img.name.removesuffix(".jpg")
    mask_root.mkdir(exist_ok=True)

    for i, mask in enumerate(merged_maskes):
        cv2.imwrite(mask_root / f"{str(i)}.png", mask)



def save_extracted_masks(
    src,
    dst,
    model,
    classes,
    conf=0.5,
):
    # if mode == 'train':
    train_src = Path(src) / "train"
    val_src = Path(src) / "val"

    train_dst = Path(dst) / "train"
    val_dst   = Path(dst) / "val"

    train_dst.mkdir(exist_ok=True, parents=True)
    val_dst.mkdir(exist_ok=True, parents=True)

    for dir in train_src.iterdir():
        (train_dst / dir.name).mkdir(exist_ok=True, parents=True)

    for dir in val_src.iterdir():
        (val_dst / dir.name).mkdir(exist_ok=True, parents=True)


    for dir in train_src.iterdir():
        for img in dir.iterdir():
            save_masks(img, train_dst / dir.name, model, classes, conf)

    for dir in val_src.iterdir():
        for img in dir.iterdir():
            save_masks(img, val_dst / dir.name, model, classes, conf)

def count_ingredients(
    imgs, 
    file,
    model,
    label,
    conf,
    classes
):
    ing_dict = {}
    for img in imgs:

        res = model.predict(
            source=img,
            conf=conf,
            retina_masks=True,
            classes=classes,
            save=False,
            verbose=False
        )[0]

        if res.masks is not None:
            for cls in res.boxes.cls:
                ing_dict[int(cls)] = 0

        for i, _ in enumerate(res.masks.xy):

            class_idx = int(res.boxes.cls[i])
            ing_dict[class_idx] += 1 

        row = ','.join([str(ing_dict.get(c, '')) for c in classes])
        file.write(f"{row},{label}" + "\n")


def save_ingredients(
    model,
    src,
    dst,
    classes,
    conf=0.6
):

    train_src = Path(src) / "train"
    val_src = Path(src) / "val"

    train_dst = Path(dst) / "train"
    val_dst   = Path(dst) / "val"

    train_dst.mkdir(exist_ok=True, parents=True)
    val_dst.mkdir(exist_ok=True, parents=True)


    with open(train_dst / "ingredients.csv", 'a') as file:
        cols = ','.join([str(cls) for cls in classes])
        file.write(cols + "\n")
        for dir in train_src.iterdir():
            count_ingredients(dir.iterdir(), file, model, dir.name, conf, classes)


    with open(val_dst / "ingredients.csv", 'a') as file:
        cols = ','.join([str(cls) for cls in classes])
        file.write(f"{cols},target" + "\n")
        for dir in val_src.iterdir():
            count_ingredients(dir.iterdir(), file, model, dir.name, conf, classes)


def crop_resize_test(
    src,
    dst,
    width,
    height,
    model,
    classes,
    conf
):

    src_root = Path(src)
    dst_root = Path(dst) / "crops"

    dst_root.mkdir(parents=True, exist_ok=True)
    for img in src_root.iterdir():
        if img.is_file():
            resized_crop = crop_resize(img, model, width, height, conf, classes)
            if resized_crop:
                resized_crop.save(dst_root / img.name)


def save_extracted_masks_test(
    src,
    dst,
    model,
    classes,
    conf=0.5
):
    src_root = Path(src)
    dst_root = Path(dst) / "masks"
    dst_root.mkdir(parents=True, exist_ok=True)
    for img in src_root.iterdir():
        save_masks(img, dst_root, model, classes, conf)


def save_ingredients_test(
    model,
    src,
    dst,
    classes,
    conf=0.6
):
    src_root = Path(src)
    dst_root = Path(dst) / "ingredients"
    dst_root.mkdir(parents=True, exist_ok=True)
    with open(dst_root / "ingredients.csv", 'a') as file:
        cols = ','.join([str(cls) for cls in classes])
        file.write(f"{cols},target" + "\n")
        count_ingredients(src_root.iterdir(), file, model, '', conf, classes)
