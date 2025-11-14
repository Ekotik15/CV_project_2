import tensorflow as tf
import logging
import numpy as np
from config import *

logger = logging.getLogger(__name__)


class ModelTrainer:
    def __init__(self, model, data_loader):
        self.model = model
        self.data_loader = data_loader
        self.history = None

    def train(self, train_dir):
        """Обучение модели"""
        try:
            logger.info("Загрузка тренировочных данных...")

            # Загрузка изображений
            train_images = self.data_loader.load_images_from_directory(train_dir)

            if len(train_images) == 0:
                raise ValueError("Не найдено тренировочных изображений")

            logger.info(f"Загружено {len(train_images)} тренировочных изображений")

            # Разделение на train/validation
            split_index = int(len(train_images) * (1 - VALIDATION_SPLIT))
            x_train = train_images[:split_index]
            x_val = train_images[split_index:]

            logger.info(f"Разделение: {len(x_train)} train, {len(x_val)} validation")

            # Создание генераторов данных
            train_generator = self.data_loader.create_data_generator(
                x_train, batch_size=BATCH_SIZE, augment=USE_AUGMENTATION
            )
            val_generator = self.data_loader.create_data_generator(
                x_val, batch_size=BATCH_SIZE, augment=False
            )

            # Расчет шагов
            train_steps = len(x_train) // BATCH_SIZE
            val_steps = len(x_val) // BATCH_SIZE

            if train_steps == 0:
                train_steps = 1
            if val_steps == 0:
                val_steps = 1

            # Callbacks
            callbacks = [
                tf.keras.callbacks.EarlyStopping(
                    patience=10,
                    restore_best_weights=True,
                    monitor='val_loss'
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    patience=5,
                    factor=0.5,
                    min_lr=1e-6
                ),
                tf.keras.callbacks.ModelCheckpoint(
                    str(MODEL_DIR / 'best_autoencoder.h5'),
                    save_best_only=True,
                    monitor='val_loss'
                )
            ]

            # Обучение модели
            logger.info("Начало обучения...")
            history = self.model.autoencoder.fit(
                train_generator(),
                steps_per_epoch=train_steps,
                validation_data=val_generator(),
                validation_steps=val_steps,
                epochs=EPOCHS,
                callbacks=callbacks,
                verbose=1
            )

            self.history = history.history
            logger.info("OK - Обучение завершено успешно")

            return self.history

        except Exception as e:
            logger.error(f"Ошибка обучения модели: {e}")
            raise