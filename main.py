import numpy as np
import matplotlib.pyplot as plt

# --- Settings ---
corruption_type = 'fog'   # try 'snow', 'frost', etc. later
severity_level = 4        # 0 = least severe, 4 = most severe

# --- Load corrupted images and labels ---
corruption_path = f'CIFAR-10-C/{corruption_type}.npy'
labels_path = 'CIFAR-10-C/labels.npy'

all_images = np.load(corruption_path)
all_labels = np.load(labels_path)

# Each severity level has 10,000 images
start = severity_level * 10000
end = start + 10000

images = all_images[start:end]
labels = all_labels[start:end]

# --- Show 1 sample ---
plt.imshow(images[0].astype(np.uint8))
plt.title(f"Corruption: {corruption_type}, Label: {labels[0]}")
plt.axis('off')
plt.show()
