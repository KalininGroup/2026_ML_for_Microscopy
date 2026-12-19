# import required module
from pathlib import Path
from PIL import Image
import numpy as np 
import SimpleITK as sitk

# assign directory
directory = '/home/xg350208/Joscha/Code/nnU_Net_from_RWTH_Cluster/results/inference_results'
files = Path(directory).glob('*')

def transform_nifti_to_image():

    for image in files:
      image_path = str(image)
      name = image_path.split("/")[-1]
      liste = name.split(".")[0:-2]
      name = ".".join(liste)
      image_number = image_path.split(".")[0].split("/")[-1]
      
      if image_number == "plans" or image_number == "summary" :
        continue
      elif image_number == "prediction_time":
        continue
      else:
        image = sitk.GetArrayFromImage(sitk.ReadImage(image_path))
        image = np.reshape(image, (image.shape[1],image.shape[2],image.shape[0]))
        return_oneHot = np.zeros(shape = (image.shape[0], image.shape[1], 3) , dtype=np.uint8)
        
        index_pos_0 = np.where((image[:,:,0]==0))
        index_pos_1 = np.where((image[:,:,0]==1))
        index_pos_2 = np.where((image[:,:,0]==2))
        
        return_oneHot[index_pos_0] = [62, 38, 168]
        return_oneHot[index_pos_1] = [20, 190, 184]
        return_oneHot[index_pos_2] = [249, 251, 21]
        
        img = Image.fromarray(np.uint8(return_oneHot), 'RGB')
        img.save("/home/xg350208/Joscha/Code/nnU_Net_from_RWTH_Cluster/results/png_inference_results/" + name  + ".png" )


def main():
    transform_nifti_to_image()


if __name__ == "__main__":
    main()
