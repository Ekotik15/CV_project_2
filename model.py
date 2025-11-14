import tensorflow as tf
from tensorflow.keras import layers, Model
import logging

from config import *

logger = logging.getLogger(__name__)


class Autoencoder:
    def __init__(self, img_height=IMG_HEIGHT, img_width=IMG_WIDTH, latent_dim=LATENT_DIM):
        """
        Инициализация автоэнкодера
        
        Args:
            img_height (int): Высота изображения
            img_width (int): Ширина изображения  
            latent_dim (int): Размерность латентного пространства
        """
        self.img_height = img_height
        self.img_width = img_width
        self.latent_dim = latent_dim
        self.autoencoder = None
        self.encoder = None
        self.decoder = None

    def build_model(self):
        """Построение архитектуры автоэнкодера"""
        try:
            logger.info("Построение архитектуры автоэнкодера...")
            

            encoder_inputs = tf.keras.Input(shape=(self.img_height, self.img_width, 3))
            
            # Первый блок свертки
            x = layers.Conv2D(32, 3, activation="relu", padding="same")(encoder_inputs)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D(2, padding="same")(x)  # 128x128 -> 64x64
            
            # Второй блок свертки  
            x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D(2, padding="same")(x)  # 64x64 -> 32x32
            
            # Третий блок свертки
            x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D(2, padding="same")(x)  # 32x32 -> 16x16
            
            # Четвертый блок свертки
            x = layers.Conv2D(256, 3, activation="relu", padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D(2, padding="same")(x)  # 16x16 -> 8x8
            
            # Полносвязные слои для латентного представления
            x = layers.Flatten()(x)
            x = layers.Dense(512, activation="relu")(x)
            x = layers.Dropout(0.2)(x)
            encoded = layers.Dense(self.latent_dim, activation="relu")(x)
            
            self.encoder = Model(encoder_inputs, encoded, name="encoder")
            
            # ==================== ДЕКОДЕР ====================
            latent_inputs = tf.keras.Input(shape=(self.latent_dim,))
            
            # Входной полносвязный слой
            x = layers.Dense(512, activation="relu")(latent_inputs)
            x = layers.Dropout(0.2)(x)
            x = layers.Dense(8 * 8 * 256, activation="relu")(x)  # 8x8x256 = 16384
            x = layers.Reshape((8, 8, 256))(x)
            
            # Первый блок транспонированной свертки
            x = layers.Conv2DTranspose(256, 3, activation="relu", padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.UpSampling2D(2)(x)  # 8x8 -> 16x16
            
            # Второй блок транспонированной свертки
            x = layers.Conv2DTranspose(128, 3, activation="relu", padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.UpSampling2D(2)(x)  # 16x16 -> 32x32
            
            # Третий блок транспонированной свертки
            x = layers.Conv2DTranspose(64, 3, activation="relu", padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.UpSampling2D(2)(x)  # 32x32 -> 64x64
            
            # Четвертый блок транспонированной свертки
            x = layers.Conv2DTranspose(32, 3, activation="relu", padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.UpSampling2D(2)(x)  # 64x64 -> 128x128
            
            # Выходной слой
            decoder_outputs = layers.Conv2DTranspose(3, 3, activation="sigmoid", padding="same")(x)
            
            self.decoder = Model(latent_inputs, decoder_outputs, name="decoder")
            
            # ==================== АВТОЭНКОДЕР ====================
            autoencoder_outputs = self.decoder(self.encoder(encoder_inputs))
            self.autoencoder = Model(encoder_inputs, autoencoder_outputs, name="autoencoder")
            
            logger.info("Модель автоэнкодера успешно построена")
            logger.info(f"Размер латентного пространства: {self.latent_dim}")
            
            return self.autoencoder

        except Exception as e:
            logger.error(f"Ошибка построения модели: {e}")
            raise

    def compile_model(self, learning_rate=LEARNING_RATE):
        """
        Компиляция модели
        
        Args:
            learning_rate (float): Скорость обучения
        """
        try:
            if self.autoencoder is None:
                raise ValueError("Модель не построена. Сначала вызовите build_model()")
            
            # Оптимизатор
            optimizer = tf.keras.optimizers.Adam(
                learning_rate=learning_rate,
                beta_1=0.9,
                beta_2=0.999,
                epsilon=1e-07
            )
            
            # Компиляция модели
            self.autoencoder.compile(
                optimizer=optimizer,
                loss='mse',  # Mean Squared Error для реконструкции
                metrics=['mae']  # Mean Absolute Error как дополнительная метрика
            )
            
            logger.info("Модель успешно скомпилирована")
            logger.info(f"Оптимизатор: Adam (lr={learning_rate})")
            logger.info("Функция потерь: MSE")
            
        except Exception as e:
            logger.error(f"Ошибка компиляции модели: {e}")
            raise

    def summary(self):
        """Вывод информации о модели"""
        if self.autoencoder:
            print("=" * 60)
            print("АРХИТЕКТУРА АВТОЭНКОДЕРА")
            print("=" * 60)
            self.autoencoder.summary()
            
            print("\n" + "=" * 60)
            print("АРХИТЕКТУРА ЭНКОДЕРА")
            print("=" * 60)
            self.encoder.summary()
            
            print("\n" + "=" * 60)
            print("АРХИТЕКТУРА ДЕКОДЕРА")
            print("=" * 60)
            self.decoder.summary()
        else:
            logger.warning("Модель не построена. Сначала вызовите build_model()")

    def get_model_info(self):
        """Получение информации о модели в виде словаря"""
        if self.autoencoder is None:
            return {"status": "Модель не построена"}
        
        total_params = self.autoencoder.count_params()
        encoder_params = self.encoder.count_params() if self.encoder else 0
        decoder_params = self.decoder.count_params() if self.decoder else 0
        
        return {
            "status": "Модель построена",
            "input_shape": (self.img_height, self.img_width, 3),
            "latent_dim": self.latent_dim,
            "total_parameters": total_params,
            "encoder_parameters": encoder_params,
            "decoder_parameters": decoder_params,
            "layers_count": len(self.autoencoder.layers)
        }


# Дополнительная улучшенная модель (опционально)
class ImprovedAutoencoder(Autoencoder):
    """Улучшенная версия автоэнкодера с более глубокой архитектурой"""
    
    def build_improved_model(self):
        """Улучшенная архитектура для сложных данных"""
        try:
            logger.info("Построение улучшенной архитектуры автоэнкодера...")
            
            # Энкодер
            encoder_inputs = tf.keras.Input(shape=(self.img_height, self.img_width, 3))
            
            # Более глубокая архитектура
            x = layers.Conv2D(64, 3, activation="relu", padding="same")(encoder_inputs)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D(2, padding="same")(x)
            
            x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D(2, padding="same")(x)
            
            x = layers.Conv2D(256, 3, activation="relu", padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D(2, padding="same")(x)
            
            x = layers.Conv2D(512, 3, activation="relu", padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D(2, padding="same")(x)
            
            # Латентное пространство
            x = layers.Flatten()(x)
            x = layers.Dense(1024, activation="relu")(x)
            x = layers.Dropout(0.3)(x)
            encoded = layers.Dense(self.latent_dim, activation="relu")(x)
            
            self.encoder = Model(encoder_inputs, encoded, name="improved_encoder")
            
            # Декодер
            latent_inputs = tf.keras.Input(shape=(self.latent_dim,))
            
            x = layers.Dense(1024, activation="relu")(latent_inputs)
            x = layers.Dropout(0.3)(x)
            x = layers.Dense(8 * 8 * 512, activation="relu")(x)
            x = layers.Reshape((8, 8, 512))(x)
            
            x = layers.Conv2DTranspose(512, 3, activation="relu", padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.UpSampling2D(2)(x)
            
            x = layers.Conv2DTranspose(256, 3, activation="relu", padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.UpSampling2D(2)(x)
            
            x = layers.Conv2DTranspose(128, 3, activation="relu", padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.UpSampling2D(2)(x)
            
            x = layers.Conv2DTranspose(64, 3, activation="relu", padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.UpSampling2D(2)(x)
            
            decoder_outputs = layers.Conv2DTranspose(3, 3, activation="sigmoid", padding="same")(x)
            
            self.decoder = Model(latent_inputs, decoder_outputs, name="improved_decoder")
            
            # Автоэнкодер
            autoencoder_outputs = self.decoder(self.encoder(encoder_inputs))
            self.autoencoder = Model(encoder_inputs, autoencoder_outputs, name="improved_autoencoder")
            
            logger.info("Улучшенная модель автоэнкодера успешно построена")
            
            return self.autoencoder
            
        except Exception as e:
            logger.error(f"Ошибка построения улучшенной модели: {e}")
            raise


# Функция для быстрого создания модели
def create_autoencoder(model_type="standard", **kwargs):
    """
    Фабрика для создания автоэнкодера
    
    Args:
        model_type (str): Тип модели ("standard" или "improved")
        **kwargs: Параметры для инициализации
        
    Returns:
        Autoencoder: Экземпляр автоэнкодера
    """
    if model_type == "improved":
        return ImprovedAutoencoder(**kwargs)
    else:
        return Autoencoder(**kwargs)


if __name__ == "__main__":
    # Тестирование модели
    model = Autoencoder()
    model.build_model()
    model.compile_model()
    model.summary()
    
    info = model.get_model_info()
    print("\nИнформация о модели:")
    for key, value in info.items():
        print(f"  {key}: {value}")