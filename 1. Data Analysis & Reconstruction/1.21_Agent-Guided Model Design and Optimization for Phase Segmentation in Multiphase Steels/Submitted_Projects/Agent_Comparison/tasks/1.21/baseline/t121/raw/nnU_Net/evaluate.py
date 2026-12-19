from nnunet.evaluation.evaluator import evaluate_folder

#paths must include images and ground truth in nifti format 
label_path = "/home/xg350208/Joscha/Code/nnU_Net_from_RWTH_Cluster/nnUNet_raw_data_base/nnUNet_raw_data/Task150_imm/labelsTs/" 
path_inference_results = "/home/xg350208/Joscha/Code/nnU_Net_from_RWTH_Cluster/results/inference_results/"
evaluate_folder(label_path, path_inference_results, (0, 1, 2))

