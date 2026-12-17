import torch
import torchvision
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Subset
import matplotlib.pyplot as plt
import cv2
import numpy as np
from datasets import load_dataset
from pathlib import Path
import torch
from torch.nn.utils.rnn import pad_sequence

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

    def canonicalize_polygon(self, vertices):
        x, y = vertices.T
        signed_area = np.sum(
            x * np.roll(y, -1) -
            y * np.roll(x, -1)
        )
        # Clockwise orientation in image coordinates
        if signed_area < 0:
            vertices = vertices[::-1]
        # Start at the topmost, then leftmost vertex
        start = np.lexsort((vertices[:, 0], vertices[:, 1]))[0]

        return np.roll(vertices, -start, axis=0)

    def extract_room_polygons(self, image, epsilon=4, min_area=100):
        # Convert tensor from [C, H, W] to [H, W, C]
        image = image.detach().cpu().permute(1, 2, 0).numpy()
        # Denormalize from [-1, 1] to [0, 255]
        image = ((image + 1) / 2 * 255).clip(0, 255)
        image = image.astype(np.uint8)

        # Extract white room interiors
        mask = cv2.inRange(
            image,
            np.array([190, 190, 190]),
            np.array([255, 255, 255])
        )

        # Extract contours
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        # Sort rooms from top to bottom, then left to right
        contours = sorted(
            contours,
            key=lambda c: (
                cv2.boundingRect(c)[1],
                cv2.boundingRect(c)[0]
            )
        )
        polygons = []

        for contour in contours:
            if cv2.contourArea(contour) < min_area:
                continue
            polygon = cv2.approxPolyDP(
                contour,
                epsilon,
                closed=True
            ).reshape(-1, 2)

            if len(polygon) < 3 or cv2.contourArea(polygon) == 0:
                continue

            polygon = self.canonicalize_polygon(polygon)

            polygons.append(
                torch.tensor(polygon, dtype=torch.float32)
            )
        return polygons

    def extract_doors(self, image, min_area=3, epsilon=2):
        # [C, H, W] -> [H, W, C], normalized [-1, 1] -> [0, 1]
        rgb = image.detach().cpu().permute(1, 2, 0).numpy()
        rgb = ((rgb + 1) / 2).clip(0, 1)

        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

        door_mask = (
            (g > 0.6)
            & (r < 0.4)
            & (b < 0.4)
        ).astype(np.uint8) * 255

        contours, _ = cv2.findContours(
            door_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        doors = []

        for contour in contours:
            if cv2.contourArea(contour) < min_area:
                continue

            points = cv2.approxPolyDP(
                contour,
                epsilon,
                closed=False,
            ).reshape(-1, 2)

            doors.append(torch.tensor(points, dtype=torch.float32))

        return doors

    def add_vertex_index(self, x):
        polygon_ids = x[:, 2]
        vertex_indices = torch.zeros_like(polygon_ids)

        for polygon_id in torch.unique(polygon_ids):
            mask = polygon_ids == polygon_id

            vertex_indices[mask] = torch.arange(
                mask.sum(),
                device=x.device,
                dtype=x.dtype
            )

        return torch.cat([x, vertex_indices.unsqueeze(1)], dim=1)

    def normalize_polygons(self, x, resolution=256):
        x = x.clone()
        x[..., :2] = 2 * x[..., :2] / (resolution - 1) - 1
        return x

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
        
        polygons = self.extract_room_polygons(img)
        doors = self.extract_doors(img)
        all_shapes = polygons + doors

        polygons_with_index = [
            torch.cat(
                [
                    polygon,
                    torch.full(
                        (polygon.shape[0], 1),
                        i,
                        dtype=polygon.dtype,
                        device=polygon.device,
                    ),
                ],
                dim=1,
            )
            for i, polygon in enumerate(all_shapes)
        ]
        if not polygons_with_index:
            raise Exception("Empty polygon list") 
        points = torch.cat(polygons_with_index, dim=0)
        points[:,0:2] = self.normalize_polygons(points[:,0:2], resolution=self.image_size)
        points = self.add_vertex_index(points)
        return img, house_mask, points

def polygon_collate_fn(batch):
    images, masks, polygons = zip(*batch)
    images = torch.stack(images)
    masks = torch.stack(masks)

    padded_polygons = pad_sequence(
        polygons,
        batch_first=True,
        padding_value=-1,
    )
    return images, masks, padded_polygons

def get_rplan_loader(batch_size, image_size, perc=0.7):
    seed = 30
    generator = torch.Generator()
    generator.manual_seed(seed)
    dataset = RPlanDataset(image_size=image_size)
    train_dataset, test_dataset = dataset.split(perc)
    train_dataloader = DataLoader(train_dataset, 
                                  batch_size=batch_size, 
                                  shuffle=True, 
                                  generator=generator, 
                                  collate_fn=polygon_collate_fn)
    test_dataloader = DataLoader(test_dataset,  
                                 batch_size=batch_size, 
                                 shuffle=True, 
                                 generator=generator,
                                 collate_fn=polygon_collate_fn)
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
    img, mask = dataset[0]
    plt.imshow(img.squeeze().permute(2,1,0))
    plt.show()

    db_sample = dataset.sample_num(1)
    print(len(db_sample))
