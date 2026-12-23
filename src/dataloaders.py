from pathlib import Path
import pandas as pd
import numpy as np
import torch
import cv2

from PIL import Image
from typing import Optional, Union
from torch.utils.data import Dataset
from torchvision.datasets.folder import IMG_EXTENSIONS
from torchvision.transforms.v2.functional import pil_to_tensor
# from torchvision.datasets import ImageFolder

class MaskDataset(Dataset):

    def __init__(self, root_dir, transform=None, labeled=True):

        self.root_dir = root_dir
        self.transform = transform
        self.labeled = labeled


        self.masks_path = []
        self.classes = []
        self.labels = []
        self.class_to_idx = {}

        self.load_data()

    def __getitem__(self, index):

        masks_absolute, label = self.masks_path[index]

        masks_path = Path(masks_absolute)
        masks = []
        for path in masks_path.iterdir():

            img = cv2.imread(path.absolute(), cv2.IMREAD_GRAYSCALE).astype(np.uint8)
            tensor_img = torch.from_numpy(img).float()
            masks.append(tensor_img)


        mask_tensor = torch.stack(masks, dim=0)
        if self.transform:
            mask_tensor = self.transform(mask_tensor)
        
        return mask_tensor, label


    def __len__(self):
        return len(self.data)


    def load_data(self):

        root_path = Path(self.root_dir)
        if not root_path.exists():
            raise Exception(f"{str(self.root_dir)} not exists")

        if self.labeled:
            for idx, item in enumerate(root_path.iterdir()):
                self.class_to_idx[item.name] = idx
                self.classes.append(item.name)
        
            for item in root_path.iterdir():

                label = item.name
                for masks_dir in item.iterdir():
                    self.masks_path.append((masks_dir.absolute(), label))
                    self.labels.append(label)
        
        else:
            self.masks_path = [
              (masks.absolute(), -1)  for masks in root_path.iterdir()
            ]



class ImageDataset(Dataset):

    def __init__(
        self,
        root: Union[str, Path],
        transform: Optional[callable] = None,
        labeled: bool = True,
        to_tensor = False
    ):

        self.root = Path(root)
        self.labeled = labeled
        self.transform = transform

        self.classes = []
        self.targets = []
        self.class_to_idx = {}
        self.imgs = []
        self.to_tensor = to_tensor

        self.load()

        self.targets = [target for _, target in self.imgs]

    def labeled_dir(self, root_dir: Path):

        self.classes = sorted([
            d.name for d in root_dir.iterdir()
            if d.is_dir()
        ])

        self.class_to_idx = {
            cls: idx for idx, cls in enumerate(self.classes)
        }

        for cls_name, cls_idx in self.class_to_idx.items():

            class_dir = root_dir / cls_name

            for img in class_dir.iterdir():

                if not img.is_file():
                    continue

                if img.suffix.lower() not in IMG_EXTENSIONS:
                    continue

                self.imgs.append((img.absolute(), cls_idx))

    def load_imgs(self, root_dir: Path):

        self.imgs = [
            (img.absolute(), -1)
            for img in root_dir.iterdir()
            if img.is_file() and img.suffix.lower() in IMG_EXTENSIONS
        ]

    def load(self):

        if not self.root.is_dir():
            raise FileNotFoundError(self.root)

        if self.labeled:
            self.labeled_dir(self.root)
        else:
            self.load_imgs(self.root)


    def image_loader(self, path: Union[str, Path]):

        with Image.open(path) as img:
            return img.convert("RGB")


    def __getitem__(self, index: int):

        path, target = self.imgs[index]

        sample = self.image_loader(path)

        if self.transform is not None:
            sample = self.transform(sample)

        return sample, target


    def __len__(self):
        return len(self.imgs)


class FusionDataset(Dataset):

    def __init__(
        self,
        root_dir: Union[str, Path],
        transform: Optional[callable] = None,
        split_name: str ='train',
        labeled: bool =True
    ):

        self.split_name = split_name if labeled else ''
        self.labeled = labeled

        self.make_datasets(root_dir, transform)


    def make_datasets(self, root_dir, transform):
    
        self.root_path = Path(root_dir)


        masks_root = self.root_path / "masks" / self.split_name
        self.masks = MaskDataset(masks_root, transform, self.labeled)

    
        crop_root = self.root_path / "crops" / self.split_name
        self.imgs = ImageDataset(crop_root, transform, self.labeled)

        ing_root = self.root_path / "ingredients" / self.split_name / "ingredients.csv"
        self.ingredients_df = pd.read_csv(ing_root)
        self.ingredients_df.fillna(0.0, inplace=True)



    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:

        mask, _ = self.masks.__getitem__(index)
        img_rgb, target = self.imgs.__getitem__(index)
        img_tensor = pil_to_tensor(img_rgb)


        ing_vec = torch.from_numpy(
            self.ingredients_df.iloc[index, [0, 1, 2, 3]].to_numpy()
            .copy()
            .astype(np.float16)
        )
        _, w, h = mask.shape
        vector_map = ing_vec[:, None, None].expand(-1, w, h)

        tensor = torch.cat((img_tensor, mask, vector_map), dim=0)
        return tensor, target  


    def __len__(self):
        return len(self.imgs)


    def get_ingredients(self, path: Path):

        all_ings = []
        for item in path.iterdir():

            csv_path = path / item.name / "ingredients.csv"
            csv = pd.read_csv(csv_path)
            all_ings.extend(csv.to_numpy().astype(np.float32).tolist())


        all_ings = np.array(all_ings)
        all_ings = np.nan_to_num(all_ings).astype(np.float32)

        return all_ings
