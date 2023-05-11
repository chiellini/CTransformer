
# import dependency library
# import random
# import collections
import torch
# import numpy as np
# from scipy import ndimage
# from skimage.transform import resize
# from scipy.ndimage.morphology import distance_transform_edt


import numpy as np
from gtda.homology import CubicalPersistence
from gtda.diagrams import PairwiseDistance

def calculate_wasserstein_distance(tensor1, tensor2):
    # Create a CubicalPersistence transformer
    cp = CubicalPersistence()

    # Compute the persistence diagrams for the input tensors
    dgm1 = cp.fit_transform(tensor1[np.newaxis, ...])[0]
    dgm2 = cp.fit_transform(tensor2[np.newaxis, ...])[0]

    # Create a PairwiseDistance transformer to calculate the Wasserstein distance
    pwd = PairwiseDistance(metric='wasserstein', metric_params={'p': 2})

    # Calculate the Wasserstein distance between the persistence diagrams
    wasserstein_dist = pwd.fit_transform([dgm1, dgm2])[0, 1]

    return wasserstein_dist

# Example usage
tensor1 = np.random.rand(112, 128, 176)
tensor2 = np.random.rand(112, 128, 176)

wasserstein_dist = calculate_wasserstein_distance(tensor1, tensor2)
print(f'Wasserstein distance: {wasserstein_dist}')