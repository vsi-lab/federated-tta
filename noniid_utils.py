import numpy as np
from torch.utils.data import Subset
import random

def dirichlet_partition(labels, num_clients, alpha):
    """
    Dirichlet-based class imbalance.
    Returns a list of index lists, one per client.
    """
    labels = np.array(labels)
    classes = np.unique(labels)
    client_indices = [[] for _ in range(num_clients)]

    for c in classes:
        idx_c = np.where(labels == c)[0]
        np.random.shuffle(idx_c)

        proportions = np.random.dirichlet(alpha * np.ones(num_clients))
        proportions = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        splits = np.split(idx_c, proportions)

        for i in range(num_clients):
            client_indices[i].extend(splits[i])

    return client_indices


def volume_imbalance(indices, min_size=100, max_size=2000):
    """
    Randomly subsample different dataset sizes per client.
    """
    new_indices = []
    for idx in indices:
        size = random.randint(min_size, min(len(idx), max_size))
        new_indices.append(random.sample(idx, size))
    return new_indices
