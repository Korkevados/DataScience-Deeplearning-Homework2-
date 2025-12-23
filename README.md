# Siamese Network for Face Recognition

This project implements a Siamese Neural Network for one-shot face recognition on the LFW (Labeled Faces in the Wild) dataset using PyTorch.

## Features
- **Siamese Architecture**: CNN-based encoder with shared weights.
- **Grayscale Processing**: Optimized for 1-channel image input.
- **Two-Phase Pipeline**: Separated dataset creation and model training.
- **Configurable**: All hyperparameters managed via `config.env`.
- **One-Shot Evaluation**: Pairwise verification on unseen test subjects.

## Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Dataset Structure**:
   Ensure the `lfw2` dataset is located in the root directory (or update `DATASET_PATH` in `config.env`).

## Usage

### Phase A: Dataset Creation
Prepare the dataset (split, normalize, generate pairs):
```bash
python create_dataset.py
```
This will:
1. Split people into Train/Val/Test (saved to `data/*_list.txt`).
2. Compute normalization stats from Training set (saved to `data/normalization_stats.npy`).
3. Generate balanced positive/negative pairs for training (saved to `data/train_pairs.npy`).

### Phase B: Model Training
Train the Siamese Network:
```bash
python train_model.py
```
This will:
1. Load configuration from `config.env`.
2. Train the model using the generated pairs.
3. Log metrics to TensorBoard (`logs/`).
4. Save checkpoints to `checkpoints/`.
5. Evaluate on the Test set after each epoch.

## LFW Pair Protocol Mode (pairsDevTrain / pairsDevTest)
If you want to follow the classic LFW verification protocol using the provided pair lists:
- Training pairs: `Test_train_split/pairsDevTrain.txt`
- Test pairs: `Test_train_split/pairsDevTest.txt`

Set in `config.env`:
- `PAIR_SOURCE=lfw_protocol`
- `LFW_PAIRS_TRAIN_PATH=Test_train_split/pairsDevTrain.txt`
- `LFW_PAIRS_TEST_PATH=Test_train_split/pairsDevTest.txt`

### Boosting test size via augmentation (optional)
To evaluate each test pair multiple times with random transforms (test-time augmentation), set:
- `USE_TEST_AUGMENTATION=true`
- `TEST_AUGMENTATION_REPEATS=3` (or higher)

## Configuration (`config.env`)
Modify `config.env` to change:
- **Model Architecture**: `ENCODER_CHANNELS`, `EMBEDDING_SIZE`, etc.
- **Training**: `LEARNING_RATE`, `BATCH_SIZE`, `NUM_EPOCHS`.
- **Data**: `IMAGE_SIZE`, `AUGMENTATION`, `NUM_PAIRS`.

## Results
- **Checkpoints**: Saved in `checkpoints/`.
- **Logs**: View with TensorBoard: `tensorboard --logdir=logs`.
- **Visualizations**: Saved in `results/` (training curves, confusion matrix, example predictions).
