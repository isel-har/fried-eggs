from torchvision.datasets.folder import IMG_EXTENSIONS
from sklearn.model_selection import train_test_split
from torchvision.datasets import ImageFolder
from torchvision.transforms import v2
from torchvision import transforms
from PIL import Image, ImageOps
from pathlib import Path
import numpy as np
import torch
import cv2

def default_transform(to_tensor=True):

    pipeline = [transforms.Resize((224, 224))]
    if to_tensor:
        pipeline.append(transforms.ToTensor())
    pipeline.extend(
        [ 
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.ConvertImageDtype(torch.float32)
        ]
    )

    return transforms.Compose(pipeline)


def load_transformed_imgs(path, transform=None):

    root = Path(path)

    if not root.exists():
        return None

    if not transform:
        transform = default_transform()

    imgs = ImageFolder(root, transform=transform)
    if len(imgs) == 0:
        return None
    return imgs


def load_train_val_imgs(dst):

    train_imgs = load_transformed_imgs(dst / "train")
    val_imgs = load_transformed_imgs(dst / "val")

    return train_imgs, val_imgs


def resize_(img, width, height, resize=True):

    pil_img = Image.fromarray(img)

    pil_img = pil_img.resize((width, height), resample=Image.Resampling.LANCZOS) if resize else pil_img
    return pil_img


def split(src, dst, val_size):

    if val_size == 0:
        return

    src_root = Path(src)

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

    return len(train), len(val)


def crop_resize(
    img,
    model,
    width,
    height,
    conf,
    classes,
    resize=True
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
    crop = resize_(crop, width, height, resize)
    return crop


def resize_split(src, dst, width, height, save=True):

    train_dir = Path(src) / "train"
    val_dir = Path(src) / "val"

    dest_train = Path(dst) / "train"
    dest_val = Path(dst) / "val"

    for item in train_dir.iterdir():
        (dest_train / item.name).mkdir(exist_ok=True, parents=True)
        (dest_val / item.name).mkdir(exist_ok=True, parents=True)


    for item in train_dir.iterdir():

        if not item.is_dir():
            continue

        for img in item.iterdir():

            if not img.is_file():
                continue

            with Image.open(img) as pil_img:
                pil_img = pil_img.resize(
                    (width, height),
                    resample=Image.Resampling.LANCZOS
                )

                if save:
                    pil_img.save(dest_train / item.name / img.name)


    for item in val_dir.iterdir():
    
        if not item.is_dir():
            continue

        for img in item.iterdir():

            if not img.is_file():
                continue

            with Image.open(img) as pil_img:
                pil_img = pil_img.resize(
                    (width, height),
                    resample=Image.Resampling.LANCZOS
                )

                if save:
                    pil_img.save(dest_val / item.name / img.name)



def crop_resize_images(
    src,
    dst,
    width,
    height,
    model,
    classes,
    conf,
    operation="train"
):

    src_dir = Path(src) / operation
    dst_dir = Path(dst) / operation

    dst_dir.mkdir(exist_ok=True, parents=True)

    for dir in src_dir.iterdir():
        (dst_dir / dir.name).mkdir(exist_ok=True, parents=True)


    for dir in src_dir.iterdir():
        for img in dir.iterdir():

            resized_crop = crop_resize(img, model, width, height, conf, classes)
            if resized_crop:
                resized_crop.save(dst_dir / dir.name / img.name)


    if operation != "train":
        return

    val_src = Path(src) / "val"
    val_dst   = Path(dst) / "val"
    val_dst.mkdir(exist_ok=True, parents=True)
 
    for dir in val_src.iterdir():
        (val_dst / dir.name).mkdir(exist_ok=True, parents=True)

    for dir in val_src.iterdir():
        for img in dir.iterdir():
            resized_crop = crop_resize(img, model, width, height, conf, classes)
            if resized_crop:
                resized_crop.save(val_dst / dir.name / img.name)




def transformations():
    return {
        "rotation": v2.RandomRotation(degrees=(24, 66)),
        "blur": v2.GaussianBlur(kernel_size=(21, 41), sigma=(8, 20)),
        "contrast": v2.ColorJitter(contrast=(0.2, 2.5)),
        "illumination": v2.ColorJitter(brightness=0.8, contrast=0.8),
        "scaling": v2.RandomResizedCrop((224, 224)),
        "projective": v2.RandomPerspective(distortion_scale=0.6, p=1.0),
    }


def augment(img, transformations, layers, save=True):

    if img.suffix.lower() not in IMG_EXTENSIONS:
        return
    transformed = None
    with Image.open(img) as image:
        image = image.convert("RGB")
        image = ImageOps.exif_transpose(image)

        for t in transformations:

            aug_ins = layers.get(t.lower())

            if aug_ins is None:
                print(f"Unknown augmentation: {t}")
                continue

            if img.stem.find(f"_{t.lower()}.png") != -1:
                print(f"Skipping {img_aug_name.name}: already augmented")
                continue
            
            img_aug_name = img.with_name(f"{img.stem}_{t.lower()}.png")
            if img_aug_name.exists():
                print(f"Skipping {img_aug_name.name}: already exists")
                continue

            transformed = aug_ins(image)
            if save:
                transformed.save(img_aug_name)
    return transformed



def augmentation(src, augs): # for labeled directory

    if len(augs) == 0:
        return

    src = Path(src)
    # can create new augmentation dirs!
    layers = transformations()

    for item in src.iterdir():

        if not item.is_dir():
            continue

        for img in item.iterdir():
            augment(img, augs, layers)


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
    operation="train"
):

    train_src = Path(src) / operation
    train_dst = Path(dst) / operation
    train_dst.mkdir(exist_ok=True, parents=True)


    for dir in train_src.iterdir():
        (train_dst / dir.name).mkdir(exist_ok=True, parents=True)
    for dir in train_src.iterdir():
        for img in dir.iterdir():
            save_masks(img, train_dst / dir.name, model, classes, conf)


    if operation != "train":
        return

    val_src = Path(src) / "val"
    val_dst   = Path(dst) / "val"
    val_dst.mkdir(exist_ok=True, parents=True)

    for dir in val_src.iterdir():
        (val_dst / dir.name).mkdir(exist_ok=True, parents=True)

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
    conf=0.5,
    operation="train"
):

    dir_src = Path(src) / operation
    dir_dst = Path(dst) / operation

    dir_dst.mkdir(exist_ok=True, parents=True)


    with open(dir_dst / "ingredients.csv", 'w') as file:
        cols = ','.join([str(cls) for cls in classes])
        file.write(f"{cols},target" + "\n")
        for dir in dir_src.iterdir():
            count_ingredients(dir.iterdir(), file, model, dir.name, conf, classes)


    if operation != "train":
        return

    val_dst   = Path(dst) / "val"
    val_src = Path(src) / "val"
    val_dst.mkdir(exist_ok=True, parents=True)

    with open(val_dst / "ingredients.csv", 'w') as file:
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
