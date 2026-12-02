import torch
import torchvision
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Subset
import matplotlib.pyplot as plt
import cv2
import numpy as np
from datasets import load_dataset

class BlueprintDataset(Dataset):
    path = "data/blueprints"
    transform = transforms.Compose([
        transforms.ToTensor(),          # Converts PIL image to [0, 1] tensor of shape (C, H, W)
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Maps range to [-1, 1]
    ])

    def __init__(self, height=640, width=640):
        self.height = height
        self.width = width
        data_dir = Path(self.path)
        self.images = list(data_dir.rglob("*"))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert("RGB")
        tensor_image = self.transform(image).unsqueeze(0)
        return tensor_image

class CustomCIFARDataset(Dataset):
    def __init__(self, root="./data", train=True, transform=None):

        # Download and load CIFAR-10
        self.dataset = torchvision.datasets.CIFAR10(
            root=root,
            train=train,
            download=True
        )

        self.transform = transform

        self.classes = self.dataset.classes

    def __len__(self):
        # Return the number of images
        return len(self.dataset)

    def sample(self, percentage, seed=None):
        if not 0 < percentage <= 100:
            raise ValueError("Percentage must be in (0, 100].")

        n_samples = int(len(self) * percentage / 100)

        generator = torch.Generator()

        if seed is not None:
            generator.manual_seed(seed)

        indices = torch.randperm(
            len(self),
            generator=generator
        )[:n_samples].tolist()

        return Subset(self, indices)

    def sample_num(self, num, seed=None):
            n_samples = num
    
            generator = torch.Generator()
    
            if seed is not None:
                generator.manual_seed(seed)
    
            indices = torch.randperm(
                len(self),
                generator=generator
            )[:n_samples].tolist()
    
            return Subset(self, indices)

    def __getitem__(self, idx):

        # Get image and label
        image, label = self.dataset[idx]

        # Apply transformations if provided
        if self.transform is not None:
            image = self.transform(image)

        return image, label

class RPlanDataset(Dataset):
    def __init__(self, split="train", hf_name="metindeder/rplan-floorplan-edited", image_size=256):
        self.ds = load_dataset(hf_name)[split]
        self.image_size = image_size

    def __len__(self):
        return len(self.ds)

    def split(self, train_fraction=0.8, seed=42):
        if not 0 < train_fraction < 1:
            raise ValueError("train_fraction must be between 0 and 1")

        indices = torch.randperm(
            len(self),
            generator=torch.Generator().manual_seed(seed),
        ).tolist()

        train_size = int(len(self) * train_fraction)
        return (
            Subset(self, indices[:train_size]),
            Subset(self, indices[train_size:]),
        )

    def __getitem__(self, idx):
        house_mask = self.ds[idx]["conditioning_image"]

        transform = transforms.Compose([
            transforms.Resize(
                (self.image_size, self.image_size),
                interpolation=transforms.InterpolationMode.NEAREST
            ),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
        ])
        house_mask = transform(house_mask)

        pil_img = self.ds[idx]["image"]
        transform = transforms.Compose([
            transforms.Resize(
                (self.image_size, self.image_size),
                interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        img = transform(pil_img)

        return img, house_mask

def get_rplan_loader(batch_size, image_size, perc=0.7):
    seed = 30
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_dataset = RPlanDataset(image_size=image_size)
    train_dataset, test_dataset = train_dataset.split(perc)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator)
    test_dataloader = DataLoader(test_dataset,  batch_size=batch_size, shuffle=True, generator=generator)
    return train_dataloader, test_dataloader

if __name__ == "__main__":
    transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            )
    ])
    dataset = CustomCIFARDataset(transform=transform)
    img,_ = dataset[0]
    plt.imshow(img.squeeze().permute(2,1,0))
    plt.show()

    db_sample = dataset.sample_num(1)
    print(len(db_sample))
