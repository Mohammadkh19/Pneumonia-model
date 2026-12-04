MIAI 504 - Project 13: Pneumonia detection from chest X-rays
Part 1 (CNN from scratch) - shared files for part 2 (transfer learning)

Unzip in the project folder and keep the folder structure as it is.


CONTENTS
--------
splits/
    train.csv, val.csv, test.csv - the split used by both parts.
    - test = the original test folder, unchanged.
    - train / val = the original train and val folders merged and split again about 80/20,
      by patient (the original val folder has only 16 images).
    These files must be used as they are: a new split would make the results of the two parts
    impossible to compare.

part2_transfer_learning_starter.ipynb
    Starter notebook for part 2 (PyTorch). Section 0 is the same code as in part 1 (split loading,
    image loading, class weights, metrics, save_test_results). Sections 1 to 4 are the transfer
    learning part (lecture 05): pretrained model choice, frozen base + new classifier,
    fine-tuning, hyperparameter tuning. Section 5 saves the test results, section 6 compares
    all the models.

part1_cnn_from_scratch.ipynb
    The full part 1 notebook, with outputs.

part1_summary.md
    Summary of part 1: setup, what was done, results and main findings.

requirements.txt
    Exact library versions used in part 1 (Python 3.14.2).

results/
    - part1_*_test_metrics.json and part1_*_test_predictions.csv: test results of 3 part 1
      models. The official part 1 result is part1_cnn_a_shape_weights.
    - part1_validation_results.csv: validation metrics of the section 4 models.
    - part1_section_6_3_validation_results.csv: validation metrics of versions A, B, C (section 6.3).


SETUP
-----
GPU: install torch first from the CUDA index, then the rest:
    pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
    pip install -r requirements.txt

Dataset (Kaggle): https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
The notebook downloads it automatically if it is not in data/chest_xray.


SHARED CONVENTIONS
------------------
- Labels: NORMAL = 0, PNEUMONIA = 1 (pneumonia is the positive class).
- Seed: 42 (set_seed() in the notebook).
- Metrics: accuracy, precision, recall, specificity, F1 and AUC, threshold 0.5.
- Model selection on the validation set only; the test set is used once, at the end.
- Class weights in the loss for the class imbalance (cell already in the starter notebook).
- Images: central square crop, then resize. Part 1 uses 150x150 grayscale. For a pretrained
  model use RGB at the model input size, for example:
      load_images(train_df, 224, "rgb", cache_name="train")
  The crop must be kept: normal images are almost square and pneumonia images are wider, so
  squeezing them lets the model learn the shape instead of the lungs (98% on validation but
  75% on test in the first version of part 1; see sections 3.2 and 6.2 of the part 1 notebook).
  load_images returns values 0-255; to_tensor() applies the ImageNet normalization expected by
  the torchvision pretrained models.


EXPECTED FROM PART 2
--------------------
- The 2 files created by save_test_results() in results/
  (<name>_test_metrics.json and <name>_test_predictions.csv).
- The part 2 notebook, to merge the two into one.
- The part 2 validation results, for the before / after tables.

Final step (both parts): comparison table, ROC curves of both parts on the same plot, conclusion.
