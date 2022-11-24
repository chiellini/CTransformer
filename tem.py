
# import dependency library
import random
import collections
import torch
import numpy as np
from scipy import ndimage
from skimage.transform import resize
from scipy.ndimage.morphology import distance_transform_edt

def main():
    class Base(object):
        #  sample random variables
        def sample(self, *shape):
            return shape

        #  define transformation actions
        def tf(self, image_list, k=0):  # By default, img is formatted as list as [raw, target]
            ## If reuse is set as True, no sampling is needed
            return image_list

        # define how to call tf, all the subclass will have this function
        # they can be called, and then execute the override tf function
        def __call__(self, image_list, dim=3, reuse_pros=False):  #
            print('base executed',image_list)
            # resampling parameters and set self properties
            if not reuse_pros:
                raw_im = image_list if isinstance(image_list, np.ndarray) else image_list[0] # read raw image
                shape = raw_im.shape
                assert len(shape) == 3, "only support 3-dim data"
                self.sample(*shape)

            if isinstance(image_list, collections.Sequence): # raw_mem, labeled_mem, labeled_nuc
                return [self.tf(x, k) for k, x in enumerate(image_list)]
            else:
                return self.tf(image_list)

    a=Base()
    a(10)

if __name__ == "__main__":
    main()
