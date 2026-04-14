import numpy as np
from src.preprocessing.skeleton_preprocess import preprocess_skeleton

# load 1 file npy
data = np.load("data_processed/benchpress/bench_press_1.npy")

print("Before:", data.shape)

processed = preprocess_skeleton(data)

print("After:", processed.shape)