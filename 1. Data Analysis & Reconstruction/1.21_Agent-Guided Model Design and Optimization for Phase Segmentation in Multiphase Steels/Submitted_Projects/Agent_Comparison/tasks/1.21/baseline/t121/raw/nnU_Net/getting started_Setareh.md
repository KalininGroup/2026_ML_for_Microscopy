nnUNet

How to run new training with new training data on slurm workload manager:

1. Store the image data into the folder "data". Depending on the test and training data, the images should be assigned to the proper folder.
2. Delete currently existing folders "nnUNet_raw_data_base", "results" and "nnUNet_preprocessed"
3. run the file "python prepare_folder_structure_and_images.py" in the terminal
4. export the variables in the terminal
	- export nnUNet_raw_data_base="/directory_to_folder/nnUNet_raw_data_base"
	- export nnUNet_preprocessed="/directory_to_folder/nnUNet_preprocessed"
	- export RESULTS_FOLDER="/directory_to_folder/results"
5. run "nnUNet_plan_and_preprocess -t 150 -pl3d None" in the terminal when using only 2D Images for Training
6. add the file splits_final.pkl to the folder "nnUNetpreprocessed/Task155_imm" - this splits the training set into training and validation set (valset takes fold 0)
7. run the batch script called "newjob" with the command: sbatch newjob - the file is in the folder "/home/jk632620/jobs/nnUNet/nnunet/run"


How to inference new data:
delete the images in the folders nnUNet_raw_database (imagesTs), nnUNet_new_data, data_to_predict, inference_results and png_inference_results
1. store the data into the folder "nnUNet_new_data"


2. run the file "python edit_images_to_nifti_and_assign_to_folder_structure.py" in the terminal
it automatically copies the file to the folder "/nnUNet_data_to_predict/testing/input", but we are not yet sure why exactly. 
It always copied the data that we place in the nnUNet_new_data to nnUnet_data_to_predict/testig/input and recognizes them. 
Basically the edit_images_to_nifti_and_assign_to_folder_structure.py code cares about those in the predict directory.
(no 3.)!
4. run the batch script called "newpreditction" with the command: sbatch newprediction which is in folder "/nnUNet/nnunet/inference", sbatch newprediction
5. after the prediction is completed: run the file "python nifti_to_image.py" in the terminal
6. the predicted png masks are stored in the folder "results/png_inference_results" 

