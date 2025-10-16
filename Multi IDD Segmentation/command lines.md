### To predict the image
python predict.py --model <model_path> --input <input_image_path>


### To train the model
python train.py --train_img_dir <train_image_directory> --train_json_dir <train_json_directory> --val_img_dir <val_image_directory> --val_json_dir <val_json_directory> --batch_size <batch_size> --epochs <num_epochs> --patience <patience_number>