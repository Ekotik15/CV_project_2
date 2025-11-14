import os
import cv2
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers
import logging

from config import *

logger = logging.getLogger(__name__)


class DataLoader:
    def __init__(self, img_height=IMG_HEIGHT, img_width=IMG_WIDTH):
        self.img_height = img_height
        self.img_width = img_width

    def validate_dataset_structure(self):
        """Проверка наличия всех необходимых директорий"""
        required_dirs = [TRAIN_DIR, PROLIV_DIR, TEST_DIR / "imgs"]
        missing_dirs = []

        for dir_path in required_dirs:
            if not dir_path.exists():
                missing_dirs.append(str(dir_path))

        if missing_dirs:
            raise FileNotFoundError(
                f"Отсутствуют необходимые директории: {', '.join(missing_dirs)}"
            )

        if not TEST_ANNOTATIONS.exists():
            raise FileNotFoundError(f"Отсутствуют аннотации: {TEST_ANNOTATIONS}")

        logger.info("OK - Структура данных валидна")

    def preprocess_image(self, img):
        """Предобработка изображения с сохранением пропорций"""
        try:
            h, w = img.shape[:2]

            # Ресайз с сохранением пропорций + padding
            scale = min(self.img_height / h, self.img_width / w)
            new_h, new_w = int(h * scale), int(w * scale)

            resized = cv2.resize(img, (new_w, new_h))

            # Добавляем паддинг до нужного размера
            delta_h = self.img_height - new_h
            delta_w = self.img_width - new_w

            top = delta_h // 2
            bottom = delta_h - top
            left = delta_w // 2
            right = delta_w - left

            padded = cv2.copyMakeBorder(
                resized, top, bottom, left, right,
                cv2.BORDER_CONSTANT, value=[0, 0, 0]
            )

            return padded.astype('float32') / 255.0

        except Exception as e:
            logger.error(f"Ошибка предобработки изображения: {e}")
            return None

    def load_images_from_directory(self, data_dir):
        """Загрузка изображений из директории"""
        images = []
        valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')

        data_path = Path(data_dir)
        if not data_path.exists():
            raise FileNotFoundError(f"Директория {data_dir} не найдена")

        image_paths = []
        for ext in valid_extensions:
            image_paths.extend(data_path.glob(f"**/*{ext}"))
            image_paths.extend(data_path.glob(f"**/*{ext.upper()}"))

        logger.info(f"Найдено {len(image_paths)} изображений в {data_dir}")

        successful_loads = 0
        for img_path in image_paths:
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    logger.warning(f"Не удалось загрузить: {img_path}")
                    continue

                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                # Используем улучшенную предобработку
                processed_img = self.preprocess_image(img)
                if processed_img is not None:
                    images.append(processed_img)
                    successful_loads += 1

            except Exception as e:
                logger.error(f"Ошибка загрузки {img_path}: {e}")
                continue

        logger.info(f"Успешно загружено {successful_loads}/{len(image_paths)} изображений")

        if len(images) == 0:
            raise ValueError(f"Не найдено валидных изображений в {data_dir}")

        return np.array(images)

    # В data_loader.py улучшить аугментацию
    def create_data_augmentation(self):
        return tf.keras.Sequential([
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.2),
            layers.RandomZoom(0.2),
            layers.RandomContrast(0.3),
            layers.RandomBrightness(0.2),
        ])
    def create_data_generator(self, images, batch_size=BATCH_SIZE, augment=False):
        """Создание генератора данных"""
        data_augmentation = self.create_data_augmentation() if augment else None

        def generator():
            while True:
                indices = np.random.permutation(len(images))
                for i in range(0, len(images), batch_size):
                    batch_indices = indices[i:i + batch_size]
                    batch_images = images[batch_indices]

                    if augment and data_augmentation:
                        batch_images = data_augmentation(batch_images, training=True)

                    yield batch_images, batch_images

        return generator

    def load_annotations(self, annotations_file):
        """Загрузка аннотаций с обработкой комментариев и проверкой файлов"""
        annotations = {}
        try:
            with open(annotations_file, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()

                    # Пропускаем пустые строки и комментарии
                    if not line or line.startswith('#'):
                        continue

                    parts = line.split()
                    if len(parts) >= 2:
                        img_name = parts[0]
                        try:
                            label = int(parts[1])
                            # Проверяем, что метка 0 или 1
                            if label not in [0, 1]:
                                logger.warning(f"Некорректная метка {label} в строке {line_num}. Должна быть 0 или 1")
                                continue
                            annotations[img_name] = label
                        except ValueError:
                            logger.warning(f"Некорректная метка в строке {line_num}: {line}")
                    else:
                        logger.warning(f"Некорректный формат в строке {line_num}: {line}")

            logger.info(f"Загружено {len(annotations)} аннотаций из {annotations_file}")

            # Проверяем, есть ли аннотации
            if len(annotations) == 0:
                logger.warning("Файл аннотаций пуст или содержит только комментарии")

        except Exception as e:
            logger.error(f"Ошибка загрузки аннотаций {annotations_file}: {e}")
            raise

        return annotations