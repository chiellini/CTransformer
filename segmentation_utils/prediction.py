'''testing trained model'''
#  import dependency library
import os
import time
import numpy as np
from tqdm import tqdm
from skimage.transform import resize
import nibabel as nib
#  import user defined library
from .ProcessLib import delete_isolate_labels

def validate(valid_loader, model, savepath=None, names=None, scoring=False, verbose=False, save_format=".nii.gz",
             snapsot=None, postprocess=False, size=None):
    model.eval()
    runtimes = []
    for i, data in enumerate(tqdm(valid_loader, desc="Getting binary membrane:")):
        if scoring:
            target_cpu = data["seg_memb"][0, 0, :, :, :].numpy() if scoring else None
            x, target = data["raw_memb"], data["seg_memb"]  #
        else:
            x, nuc = data[0:2]  #
        #  go through the network
        start_time = time.time()
        pred_bin = model(x, nuc)
        elapsed_time = time.time() - start_time
        runtimes.append(elapsed_time)
        #  Regression only has one channel
        if pred_bin.shape[1] > 1:
            pred_bin = delete_isolate_labels(pred_bin)
            pred_bin = pred_bin.argmax(1) # [channel, height, width, depth]

        #  binary prediction
        pred_bin = pred_bin.cpu().numpy()
        pred_bin = pred_bin.squeeze().transpose([1, 2, 0])
        pred_bin = resize(pred_bin.astype(np.float), size, mode='constant', cval=0, order=0, anti_aliasing=False)

        #  post process
        if postprocess == True:
            pass  #

        #  save volume and snapshot data
        if snapsot is not None:
            x =  x.cpu().numpy()
            x = x.transpose([0, 1, 3, 4, 2])
            image_dict = dict(Raw=x[0, 0, :, 100, :], output_bin=pred_bin[:, 100, :])
            snapsot.show_current_images(image_dict)
        if savepath is not None:
            if "npy" in save_format.lower():
                np.save(os.path.join(savepath,  names[i].split("_")[0], "SegMemb", names[i] + "_segMemb"), pred_bin)
            elif "nii.gz" in save_format.lower():
                save_path = os.path.join(savepath, names[i].split("_")[0],  "SegMemb",  names[i] + "_segMemb.nii.gz")
                nib.save(nib.Nifti1Image((pred_bin*256).astype(np.int16), np.eye(4)), save_path)



