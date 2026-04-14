from src.dataset.dataset import SkeletonDataset

dataset = SkeletonDataset("data_final")

print("Total data:", len(dataset))

data, label = dataset[0]

print("Shape:", data.shape)
print("Label:", label)