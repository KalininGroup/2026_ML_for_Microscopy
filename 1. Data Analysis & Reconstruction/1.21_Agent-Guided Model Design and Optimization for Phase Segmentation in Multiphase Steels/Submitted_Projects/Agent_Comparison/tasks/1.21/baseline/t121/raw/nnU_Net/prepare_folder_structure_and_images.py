import skimage.io as io
import os
from PIL import Image
from pathlib import Path
from typing import Tuple, List, Union
import SimpleITK as sitk
import numpy as np
import tifffile
from skimage import color
from skimage import io
from skimage.transform import resize

def create_folders():
#outputs current path
    here = Path('.').resolve()

#sets new path based on current path - Adding required folder structure and environment variables
    nnUNet_raw_data_base = here.joinpath('nnUNet_raw_data_base')

    raw_data_dir = nnUNet_raw_data_base.joinpath('nnUNet_raw_data')
    raw_data_dir.mkdir(exist_ok=True, parents=True)

    nnUNet_preprocessed = here.joinpath('nnUNet_preprocessed')
    nnUNet_preprocessed.mkdir(exist_ok=True, parents=True)

    results_folder = here.joinpath('results')
    inference_results = results_folder.joinpath('inference_results')
    png_inference_results = results_folder.joinpath("png_inference_results")
    png_evaluation_results = results_folder.joinpath("png_evaluation_results")

    inference_results.mkdir(exist_ok = True, parents=True)
    png_inference_results.mkdir(exist_ok = True, parents=True)
    png_evaluation_results.mkdir(exist_ok = True, parents=True)

    #os.environ["nnUNet_raw_data_base"] = str(nnUNet_raw_data_base)
    #os.environ["nnUNet_preprocessed"] = str(nnUNet_preprocessed)
    #os.environ["RESULTS_FOLDER"] = str(results_folder)


# define classes as integers.
FERRITE = 0
MARTENSITE = 1
DAMAGE = 2

def convert_2d_image_to_nifti_2(input_filename, output_filename_truncated, spacing=(999, 1, 1), transform=None, is_seg = False):
  img = io.imread(input_filename)

  if len(img.shape) == 2:
    img = resize(img, (512, 512))
    
  if len(img.shape) > 2:
    img = color.rgb2gray(img)
    img = resize(img, (512, 512))
  
# thresholding for ground truth masks  
  if is_seg:
    
    
    img[(img > 0.7) & (img <= 1.0)] = DAMAGE
    img[(img > 0.45) & (img <= 0.7)] = MARTENSITE
    img[img <= 0.45] = FERRITE
  
  
  if len(img.shape) == 2: 
    img = img[None, None]  # add dimensions

  else: 
    assert len(img.shape) == 3, "image should be 3d with color channel last but has shape %s" % str(img.shape)
    img = img.transpose((2, 0, 1))
    img = img[:, None]  

  if is_seg:
    assert img.shape[0] == 1, 'segmentations can only have one color channel, not sure what happened here'
  
# transforming images to NIFTI format - adding modularity code and nifti file endings   
  for j, i in enumerate(img):
     
    if is_seg:
      i = i.astype(np.uint32)
       
    itk_img = sitk.GetImageFromArray(i)
    itk_img.SetSpacing(list(spacing)[::-1])
    if not is_seg:
      sitk.WriteImage(itk_img, output_filename_truncated + "_0000.nii.gz")
    else:
      sitk.WriteImage(itk_img, output_filename_truncated + ".nii.gz")



import numpy as np
from batchgenerators.utilities.file_and_folder_operations import *
from nnunet.dataset_conversion.utils import generate_dataset_json
from nnunet.paths import nnUNet_raw_data, preprocessing_output_dir
from nnunet.utilities.file_conversions import convert_2d_image_to_nifti

if __name__ == '__main__':
    #create the required folder structure from the function create_folders
    create_folders()

    base = "/home/xg350208/Joscha/Code/nnU_Net_from_RWTH_Cluster/data"
    # this folder should have the training and testing subfolders

    # now start the conversion to nnU-Net:
    task_name = 'Task150_imm'
    target_base = join("/home/xg350208/Joscha/Code/nnU_Net_from_RWTH_Cluster/nnUNet_raw_data_base/nnUNet_raw_data", task_name)
    target_imagesTr = join(target_base, "imagesTr")
    target_imagesTs = join(target_base, "imagesTs")
    target_labelsTs = join(target_base, "labelsTs")
    target_labelsTr = join(target_base, "labelsTr")

    maybe_mkdir_p(target_imagesTr)
    maybe_mkdir_p(target_labelsTs)
    maybe_mkdir_p(target_imagesTs)
    maybe_mkdir_p(target_labelsTr)

    # convert the training examples. Not all training images have labels, so we just take the cases for which there are
    # labels
    labels_dir_tr = join(base, 'training', 'output')
    images_dir_tr = join(base, 'training', 'input')
    training_cases = subfiles(labels_dir_tr, suffix='.png', join=False)
    
    for t in training_cases:
        unique_name = t[:-4]  # just the filename with the extension cropped away, so img-2.png becomes img-2 as unique_name
        input_segmentation_file = join(labels_dir_tr, t)
        input_image_file = join(images_dir_tr, t)

        output_image_file = join(target_imagesTr, unique_name)  # do not specify a file ending! This will be done for you
        output_seg_file = join(target_labelsTr, unique_name)  # do not specify a file ending! This will be done for you

        convert_2d_image_to_nifti_2(input_image_file, output_image_file, is_seg=False)
        convert_2d_image_to_nifti_2(input_segmentation_file, output_seg_file, is_seg=True)

    # now do the same for the test set
    labels_dir_ts = join(base, 'testing', 'output')
    images_dir_ts = join(base, 'testing', 'input')
    testing_cases = subfiles(labels_dir_ts, suffix='.png', join=False)
    for ts in testing_cases:
        unique_name = ts[:-4]
        input_segmentation_file = join(labels_dir_ts, ts)
        input_image_file = join(images_dir_ts, ts)

        output_image_file = join(target_imagesTs, unique_name)
        output_seg_file = join(target_labelsTs, unique_name)

        convert_2d_image_to_nifti_2(input_image_file, output_image_file, is_seg=False)
        convert_2d_image_to_nifti_2(input_segmentation_file, output_seg_file, is_seg=True)

    # finally we can call the utility for generating a dataset.json
    generate_dataset_json(join(target_base, 'dataset.json'), target_imagesTr, target_imagesTs, modalities={0: 'EM'},
                          labels={0: 'ferrite', 1: 'martensite', 2:"damage"}, dataset_name=task_name, license='hands off!')


