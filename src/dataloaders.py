from pathlib import Path
import pandas as pd
import numpy as np
import torch
import cv2

from PIL import Image
from typing import Optional, Union
from torch.utils.data import Dataset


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
        labeled: bool = True
    ):

        self.root = root
        self.labeled = labeled
        self.transform = transform

        self.classes = []
        self.targets = []
        self.class_to_idx = {}
        self.imgs = []

        self.load()


    def labeled_dir(self, root_dir: Path):

        for dir in root_dir.iterdir():
            if not dir.is_dir():
                raise Exception(f"{dir.name} is not a directory")
            self.classes.append(str(dir.name))


        for idx, cls in enumerate(self.classes):
            self.class_to_idx[cls] = idx


        for dir in root_dir.iterdir():
            cls = self.class_to_idx[str(dir.name)]
            for img in dir.iterdir():
                self.imgs.append((img.absolute(), cls))

    def load_imgs(self, root_dir: Path):
        self.imgs = [(img.absolute(), -1) for img in root_dir.iterdir()]
    

    def load(self):

        root_dir = Path(self.root)
        if self.labeled: self.labeled_dir(root_dir)
        else: self.load_imgs(root_dir)


    def image_loader(self, path: Union[str, Path]):
        img = None
        with open(path, "rb") as f:
            img = Image.open(f)
            return img.convert("RGB")

        return img


    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]: 

        # returns sample/transformed and target
        path, target = self.imgs[index]

        sample = self.image_loader(path)
        sample = np.array(sample)
        sample = torch.from_numpy(sample).permute(2, 0, 1)
        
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

        ing_vec = torch.from_numpy(
            self.ingredients_df.iloc[index, [0, 1, 2, 3]].to_numpy()
            .copy()
            .astype(np.float16)
        )
        _, w, h = mask.shape
        vector_map = ing_vec[:, None, None].expand(-1, w, h)

        tensor = torch.cat((img_rgb, mask, vector_map), dim=0)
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
