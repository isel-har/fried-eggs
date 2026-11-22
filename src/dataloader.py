import numpy as np
import pandas as pd
import torch
import cv2

from torchvision.datasets import ImageFolder
from torch.utils.data import Dataset
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler


class MaskDataset(Dataset):
    def __init__(self, root_dir, transform=None, load_data=True):

        self.root_dir = root_dir
        self.transform = transform

        self.data = []
        self.classes = []
        self.labels = []
        self.class_to_idx = {}

        if load_data: self.load_data()


    def __getitem__(self, index):
        x = self.data[index]
        y = self.labels[index]

        if self.transform is not None:
            x = self.transform(x)

        return x, y

    
    def __len__(self):
        return len(self.data)


    def load_data(self):

        root_path = Path(self.root_dir)
        if not root_path.exists():
            raise Exception(f"{str(self.root_dir)} not exists")

        for idx, item in enumerate(root_path.iterdir()):
            self.class_to_idx[item.name] = idx
            self.classes.append(item.name)


        for item in root_path.iterdir():

            for masks_dir in item.iterdir():

                masks_list = []
                for mask_path in masks_dir.iterdir():
                    img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

                    if img is not None:
                        tensor_img = torch.from_numpy(img).float()
                        masks_list.append(tensor_img)


                mask_tensor = torch.stack(masks_list, dim=0)
                self.data.append(mask_tensor)
                self.labels.append(self.class_to_idx[item.name])



class FusionDataset(Dataset):

    def check_datasets(self):

        if len(self.masks) != len(self.imgs):
            raise Exception(f"images {len(self.imgs)} and masks {len(self.masks)} have no equal length")

        if len(self.imgs) != len(self.ingredients):
            raise Exception(f"images {len(self.imgs)} and ingredients {len(self.ingredients)} have no equal length")

    def make_datasets(self, root_dir, transform):
        self.root_path = Path(root_dir)
        self.masks = MaskDataset(self.root_path / "masks", transform)
        self.imgs = ImageFolder(self.root_path / "images", transform) 
        self.ingredients = self.get_ingredients(self.root_path / "ingredients")


        self.classes = self.imgs.classes


    def __init__(self, root_dir, transform=None):

        self.make_datasets(root_dir, transform)
        # self.check_datasets()
    
    def __getitem__(self, index):

        mask, y = self.masks.__getitem__(index)
        img, _ = self.imgs.__getitem__(index)

        img_rgb = torch.from_numpy(np.array(img))
        img_rgb = img_rgb.permute(2, 0, 1)

        ing_vec = torch.from_numpy(self.ingredients[index])
        _, w, h = mask.shape
        vector_map = ing_vec[:, None, None].expand(-1, w, h)

        combined = torch.cat((img_rgb, mask, vector_map), dim=0)
        return combined, y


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
        # scaler = MinMaxScaler()
        # scaled = scaler.fit_transform(np.array(all_ings)).astype(np.float32)

        return all_ings
