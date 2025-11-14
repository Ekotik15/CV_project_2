# config.py - обновленные настройки
import os
from pathlib import Path

# Пути к данным
BASE_DIR = Path("dataset")
TRAIN_DIR = BASE_DIR / "train"
PROLIV_DIR = BASE_DIR / "proliv"
TEST_DIR = BASE_DIR / "test"
TEST_ANNOTATIONS = TEST_DIR / "test_annotation.txt"

# Настройки модели (упрощены для маленького датасета)
IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 16  # уменьшено
LATENT_DIM = 128 # уменьшено
EPOCHS = 100      # уменьшено

# Настройки обучения
LEARNING_RATE = 1e-4
VALIDATION_SPLIT = 0.2
USE_AUGMENTATION = True

# Настройки сохранения
MODEL_DIR = Path("saved_models")
LOG_DIR = Path("logs")
RESULTS_DIR = Path("results")

# Создание директорий
for directory in [MODEL_DIR, LOG_DIR, RESULTS_DIR]:
    directory.mkdir(exist_ok=True)