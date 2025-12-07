import os
from dotenv import load_dotenv
from typing import List, Tuple, Any

# Load environment variables from config.env
load_dotenv('config.env')

class Config:
    """
    Configuration class to load and access hyperparameters from config.env.
    """
    
    @staticmethod
    def get(key: str, default: Any = None, cast_type: type = str) -> Any:
        """
        Get value from environment variable and cast to specified type.
        """
        value = os.getenv(key)
        if value is None:
            return default
        
        if cast_type == bool:
            return value.lower() in ('true', '1', 'yes', 'on')
        
        if cast_type == list:
            # Assumes comma-separated values
            return [int(x) for x in value.split(',')]
            
        return cast_type(value)

    # Dataset Configuration
    DATASET_PATH = get('DATASET_PATH', 'lfw2')
    TRAIN_LIST_PATH = get('TRAIN_LIST_PATH', 'data/train_list.txt')
    TEST_LIST_PATH = get('TEST_LIST_PATH', 'data/test_list.txt')
    VAL_LIST_PATH = get('VAL_LIST_PATH', 'data/val_list.txt')
    TRAIN_RATIO = get('TRAIN_RATIO', 0.8, float)
    TEST_RATIO = get('TEST_RATIO', 0.2, float)
    VAL_RATIO = get('VAL_RATIO', 0.0, float)

    # Image Preprocessing
    IMAGE_SIZE = get('IMAGE_SIZE', 105, int)
    NORMALIZATION_STATS_PATH = get('NORMALIZATION_STATS_PATH', 'data/normalization_stats.npy')

    # Data Augmentation
    USE_AUGMENTATION = get('USE_AUGMENTATION', True, bool)
    ROTATION_RANGE = get('ROTATION_RANGE', 10, int)
    HORIZONTAL_FLIP_PROB = get('HORIZONTAL_FLIP_PROB', 0.5, float)

    # Pair Generation
    NUM_PAIRS_PER_PERSON = get('NUM_PAIRS_PER_PERSON', 10, int)
    POSITIVE_NEGATIVE_RATIO = get('POSITIVE_NEGATIVE_RATIO', 1.0, float)

    # Model Architecture
    ENCODER_CHANNELS = get('ENCODER_CHANNELS', [64, 128, 128, 256], list)
    ENCODER_KERNELS = get('ENCODER_KERNELS', [10, 7, 4, 4], list)
    ENCODER_STRIDES = get('ENCODER_STRIDES', [1, 1, 1, 1], list)
    ENCODER_POOLING = get('ENCODER_POOLING', [2, 2, 2, 0], list)
    EMBEDDING_SIZE = get('EMBEDDING_SIZE', 4096, int)
    USE_BATCHNORM = get('USE_BATCHNORM', True, bool)
    USE_DROPOUT = get('USE_DROPOUT', False, bool)
    DROPOUT_RATE = get('DROPOUT_RATE', 0.5, float)

    # Training Configuration
    LEARNING_RATE = get('LEARNING_RATE', 0.0001, float)
    BATCH_SIZE = get('BATCH_SIZE', 32, int)
    NUM_EPOCHS = get('NUM_EPOCHS', 100, int)
    OPTIMIZER = get('OPTIMIZER', 'adam')
    MOMENTUM = get('MOMENTUM', 0.9, float)
    WEIGHT_DECAY = get('WEIGHT_DECAY', 0.0005, float)
    LR_SCHEDULER = get('LR_SCHEDULER', 'reduce_on_plateau')
    LR_PATIENCE = get('LR_PATIENCE', 5, int)
    LR_FACTOR = get('LR_FACTOR', 0.5, float)
    EARLY_STOPPING_PATIENCE = get('EARLY_STOPPING_PATIENCE', 10, int)

    # Loss Function
    LOSS_TYPE = get('LOSS_TYPE', 'contrastive')
    CONTRASTIVE_MARGIN = get('CONTRASTIVE_MARGIN', 1.0, float)

    # Paths
    CHECKPOINT_DIR = get('CHECKPOINT_DIR', 'checkpoints')
    LOG_DIR = get('LOG_DIR', 'logs')
    RESULTS_DIR = get('RESULTS_DIR', 'results')
    BEST_MODEL_PATH = get('BEST_MODEL_PATH', 'checkpoints/best_model.pth')

    # Hardware
    DEVICE = get('DEVICE', 'cuda')
    NUM_WORKERS = get('NUM_WORKERS', 4, int)
    PIN_MEMORY = get('PIN_MEMORY', True, bool)

    @classmethod
    def print_config(cls):
        """Prints all configuration parameters."""
        print("="*40)
        print("CONFIG PARAMETERS")
        print("="*40)
        for key, value in cls.__dict__.items():
            if not key.startswith('__') and not callable(value):
                print(f"{key}: {value}")
        print("="*40)

