from dataset import RPlanDataset, get_rplan_loader
import matplotlib.pyplot as plt

dataset = RPlanDataset()
_, _, polygon1 = dataset[0]
print(polygon1.shape)

_, _, polygon2 = dataset[1]
print(polygon2.shape)

_, _, polygon3 = dataset[2]
print(polygon3.shape)

from torch.nn.utils.rnn import pad_sequence
padded_polygons = pad_sequence(
        [polygon1, polygon2, polygon3],
        batch_first=True,
        padding_value=-1,
    )
padded_polygons.shape

print("####################################")

# Works only for the 256x256 images because downsampling distorts original image
train_dataloader, test_dataloader = get_rplan_loader(batch_size=32, image_size=256)
_, _, polygons = next(iter(train_dataloader))
print(polygons.shape)
_, _, polygons = next(iter(train_dataloader))
print(polygons.shape)
_, _, polygons = next(iter(train_dataloader))
print(polygons.shape)

print("####################################")
print(polygons[0])