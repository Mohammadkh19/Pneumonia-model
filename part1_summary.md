# Part 1 summary: CNN from scratch

Project 13, pneumonia detection from chest X-rays (MIAI 504).
Dataset: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
Notebook: `part1_cnn_from_scratch.ipynb` (PyTorch, ran on GPU).

## 1. Shared setup (the same for part 2)

**Split** (folder `splits/`, please use these files and don't make a new split, or the results can't be compared):

| set | images | where they come from |
|---|---|---|
| train | 4,163 | original train + val folders, put together and split again 80/20 **by patient** |
| validation | 1,043 | same, the other 20% |
| test | 624 | the original test folder, not changed |

- The original val folder has only 16 images, that's why it was merged and split again.
- No patient is in two sets, and 26 duplicate images were removed.
- Labels: NORMAL = 0, PNEUMONIA = 1 (pneumonia is the positive class). Seed = 42 (`set_seed()`).
- Imbalance: about 3 pneumonia images for 1 normal in train, handled with class weights in the loss (NORMAL 1.936, PNEUMONIA 0.674).
- Metrics: accuracy, precision, recall, specificity, F1, AUC, threshold 0.5.
- Models are chosen on the validation set only. The test set is used once, at the end.

**Images:** every image is cropped to its **central square** and resized (150 x 150 grayscale in part 1). They are not squeezed: normal and pneumonia images don't have the same shape (normal ones are almost square, pneumonia ones are wider), and squeezing them lets the model learn the shape instead of the lungs. In part 1 the pixels are scaled to 0-1 and standardized with the train mean / std (0.5716 / 0.1762).

## 2. What I did in part 1

1. **Data exploration:** class counts, example images, image sizes and brightness, outliers, duplicates.
2. **Split and preprocessing:** split by patient, central crop, normalization, class weights, augmentation function (rotation, zoom, shift, no flips).
3. **Models, one change at a time** (all compared on validation):
   - MLP (L03) as a baseline
   - basic CNN, then a deeper CNN with 4 conv blocks (L06)
   - max vs average pooling, activations (ReLU, Leaky ReLU, ELU, tanh, sigmoid), weight initialization (zero, random, Xavier, He)
   - batch normalization, regularization (dropout, augmentation, L2, L1), losses (BCE with / without weights, softmax + CE, MSE), optimizers (SGD, momentum, Nesterov, Adagrad, RMSprop, Adam)
4. **Hyperparameter tuning:** grid search (learning rate x batch size) and random search (12 trials over 8 hyperparameters), early stopping and learning rate decrease.
5. **Evaluation on the test set:** metrics, confusion matrix, ROC curve, feature maps.
6. **Analysis of the gap between validation and test**, and 3 extra versions trying to fix it (section 6.3).

**Final model:** CNN with 4 conv blocks (32, 64, 128, 256 filters), batch norm, ReLU, max pooling, dropout 0.3, 64 dense units, weighted BCE, RMSprop, lr 0.00022, batch 16, 1.7 million parameters.

## 3. Results

| model | validation accuracy | test accuracy | test recall | test specificity | test AUC |
|---|---|---|---|---|---|
| basic CNN | 95.0% | 82.7% | 95.6% | 61.1% | 0.867 |
| final model (section 5) | 97.8% | 79.0% | 98.5% | 46.6% | 0.907 |
| version A of 6.3 (chosen on validation) | 96.4% | 79.6% | 97.4% | 50.0% | 0.904 |

The result files are in `results/`:

- `part1_*_test_metrics.json` and `part1_*_test_predictions.csv`: test results of the 3 models above. The official part 1 result is `part1_cnn_a_shape_weights` (version A, chosen on validation before the test). `part1_scratch_cnn` is the final model of section 5 and `part1_basic_cnn` is the baseline.
- `part1_validation_results.csv`: validation metrics of every model of section 4 (MLP, basic CNN, deep CNN, batch norm, regularization, tuned).
- `part1_section_6_3_validation_results.csv`: validation metrics of versions A, B, C of section 6.3 (rounded to 4 decimals). B and C have no test files because their models were not saved; their test numbers are in section 6.3 of the notebook.

## 4. Main findings

- **Validation is much higher than test** (about 98% against 79%). Almost all the errors are normal images predicted as pneumonia. Pneumonia images are found well (about 98%).
- **The test images are not the same type as the train images.** For example, 38% of the normal test images are wide, against 8% in train and 9% in validation. So validation (same source as train) doesn't show how the model does on the test images.
- **The image shape is linked to the class.** The width / height ratio alone predicts the class with AUC 0.87 on train. The first version of my notebook squeezed the images and got 75.6% on test. After looking at its errors I changed to the central crop (79.0%). This is written openly in section 3.2 of the notebook.
- **Section 6.3:** I trained 3 versions of the final model: A = more weight on the rare wide normal images, B = stronger augmentation (zoom 20%, shift 10%, rotation, brightness and contrast), C = both. The rule (fixed before using the test) chose A on a shape-balanced validation score. On the test: A 79.6%, but **B 88.0% and C 89.3%**, even though they were worse on validation. A stays the result because it was chosen before the test, but it shows that this augmentation helps a lot on images from another source.

## 5. For part 2 (transfer learning)

- Use `part2_transfer_learning_starter.ipynb`. Section 0 is the same as part 1 (loads the split, images, class weights, metrics, `save_test_results()`). Sections 1 to 4 are for the transfer learning part (lecture 05).
- For a pretrained model load the images in RGB at the model size: `load_images(train_df, 224, "rgb", cache_name="train")`. It keeps the central crop. `to_tensor()` already applies the ImageNet normalization.
- Setup (Python 3.14, exact versions in `requirements.txt`): for the GPU first `pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128`, then `pip install -r requirements.txt`. The notebook downloads the dataset if it's not in `data/chest_xray`.
- Expect validation to be around 97-98% for most models, small differences there don't mean much on the test.
- The augmentation of version B (zoom, shift, brightness / contrast) is worth trying. If you use it, it's good to mention that the idea comes from the part 1 results.

**For the final comparison I need:**
- the 2 files that `save_test_results()` creates in `results/`
- the notebook, so we merge them
- the validation results (for the tables)

Then together: comparison table, ROC curves of both parts on the same plot, conclusion.
