"""Demo for calculating cubical complexes.

This example demonstrates how to perform topological operations on
a structured array, such as a grey-scale image.
"""
import os
import shutil

def copytreethis(src, dst, symlinks=False, ignore=None):
    for item in os.listdir(src):
        s = os.path.join(src, item)
        d = os.path.join(dst, item)
        if os.path.isdir(s):
            shutil.copytree(s, d, symlinks, ignore)
        else:
            shutil.copy2(s, d)

if __name__ == '__main__':
    harddisk_folder='/media/cimda/Elements/packed membrane nucleus 3d niigz'
    target_folder='/home/cimda/zelinli/CellAtlas/DataSource/RunningDataset'
    embryo_names=sorted(os.listdir(target_folder))[-3:-1]
    # print(embryo_names)
    for embryo_name in embryo_names:
        print(embryo_name)
        the_folder_path=os.path.join(harddisk_folder,embryo_name,'AnnotatedNuc')
        the_saving_path=os.path.join(target_folder,embryo_name,'AnnotatedNuc')
        # to_delete=os.path.join(the_saving_path,'')
        if os.path.exists(the_saving_path):
            shutil.rmtree(the_saving_path)
        os.mkdir(the_saving_path)
        copytreethis(the_folder_path,the_saving_path)
