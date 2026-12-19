import skimage.io as io
import os
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

from pathlib import Path
from typing import Tuple, List, Union
import SimpleITK as sitk
import numpy as np
import tifffile
from skimage import color
from skimage import io
from skimage.transform import resize

import glob
import shutil
import os

from batchgenerators.utilities.file_and_folder_operations import *
from nnunet.dataset_conversion.utils import generate_dataset_json
from nnunet.paths import nnUNet_raw_data, preprocessing_output_dir
from nnunet.utilities.file_conversions import convert_2d_image_to_nifti


# define classes as integers.
FERRITE = 0
MARTENSITE = 1
DAMAGE = 2

#if there are some dimension errors: check image mode and convert it to RGB mode
#image = Image.open("/home/jk632620/jobs/nnUNet_new_data/Stufe0.png")
#print(image.mode)


def convert_2d_image_to_nifti_2(input_filename, output_filename_truncated, spacing=(999, 1, 1), transform=None, is_seg = False):

  img = io.imread(input_filename)
  image = Image.open(input_filename)
  print(image.mode)
  print(img.shape)
		
  #convert rgba images to rgb
  if len(img.shape) > 2:

    if img.shape[-1] > 3:
      img = color.rgba2rgb(img)
  #if len(img.shape) > 3:
    #img = color.rgba2rgb(img)
  #convert rgb images to gray
  if len(img.shape) > 2:
    img = color.rgb2gray(img)
    #img = resize(img, (512, 512))

  if len(img.shape) == 2: 
    img = img[None, None]  # add dimensions
  else: 
    assert len(img.shape) == 3, "image should be 3d with color channel last but has shape %s" % str(img.shape)
    img = img.transpose((2, 0, 1))
    img = img[:, None]  
  if is_seg:
    assert img.shape[0] == 1, 'segmentations can only have one color channel, not sure what happened here'

  for j, i in enumerate(img):
      if is_seg:
          i = i.astype(np.uint32)

      itk_img = sitk.GetImageFromArray(i)
      itk_img.SetSpacing(list(spacing)[::-1])
      if not is_seg:
          sitk.WriteImage(itk_img, output_filename_truncated + "_0000.nii.gz")
      else:
          sitk.WriteImage(itk_img, output_filename_truncated + ".nii.gz")


def assign_images_to_folders():

    #folder, with the images which you want to predict
    test_input_src = "/home/xg350208/Joscha/Code/nnU_Net_from_RWTH_Cluster/nnUNet_new_data"

    #folder, where the images will be stored - model finds the data in this folder 
    
    test_input_dir = "/home/xg350208/Joscha/Code/nnU_Net_from_RWTH_Cluster/nnUNet_data_to_predict/testing/input"
    maybe_mkdir_p(test_input_dir)
    
    for jpgfile in glob.iglob(os.path.join(test_input_src, "*.jpg")):
        shutil.copy(jpgfile, test_input_dir)

    for pngfile in glob.iglob(os.path.join(test_input_src, "*.png")):
        shutil.copy(pngfile, test_input_dir)
        #shutil.copy(pngfile, test_input_dir)


if __name__ == '__main__':
    
    assign_images_to_folders()
    base = "/home/xg350208/Joscha/Code/nnU_Net_from_RWTH_Cluster/nnUNet_data_to_predict"

    # this folder should have the training and testing subfolders
    # now start the conversion to nnU-Net:

    task_name = 'Task150_imm'
    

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
    #training_cases = subfiles(labels_dir_tr, suffix=('.png', '.jpg'), join=False)
    
    #for t in training_cases:
        #unique_name = t[:-4]  # just the filename with the extension cropped away, so img-2.png becomes img-2 as unique_name
        #input_segmentation_file = join(labels_dir_tr, t)
        #input_image_file = join(images_dir_tr, t)

        #output_image_file = join(target_imagesTr, unique_name)  # do not specify a file ending! This will be done for you
        #output_seg_file = join(target_labelsTr, unique_name)  # do not specify a file ending! This will be done for you

        # this utility will convert 2d images that can be read by skimage.io.imread to nifti. You don't need to do anything.
        # if this throws an error for your images, please just look at the code for this function and adapt it to your needs
        #convert_2d_image_to_nifti_2(input_image_file, output_image_file, is_seg=False)

        # the labels are stored as 0: background, 255: road. We need to convert the 255 to 1 because nnU-Net expects
        # the labels to be consecutive integers. This can be achieved with setting a transform
        #convert_2d_image_to_nifti_2(input_segmentation_file, output_seg_file, is_seg=True)
        #hier schreibt er für alle 255 er pixel eine 1, alles andere wird zur null; daher nur 2 farbwerte hier
        # ich muss hier define colours of the different classes in the prediction masks

    # now do the same for the test set
    labels_dir_ts = join(base, 'testing', 'output')
    images_dir_ts = join(base, 'testing', 'input')
    testing_cases = subfiles(images_dir_ts, suffix=('.png', '.jpg'), join=False)
    for ts in testing_cases:
        unique_name = ts[:-4]
        input_segmentation_file = join(labels_dir_ts, ts)
        input_image_file = join(images_dir_ts, ts)

        output_image_file = join(target_imagesTs, unique_name)
        output_seg_file = join(target_labelsTs, unique_name)

        convert_2d_image_to_nifti_2(input_image_file, output_image_file, is_seg=False)
        #convert_2d_image_to_nifti_2(input_segmentation_file, output_seg_file, is_seg=True)

    # finally we can call the utility for generating a dataset.json
    generate_dataset_json(join(target_base, 'dataset.json'), target_imagesTr, target_imagesTs, ("B"),
                          labels={0: 'ferrite', 1: 'martensite', 2:"damage"}, dataset_name=task_name, license='hands off!')

   
    
   
