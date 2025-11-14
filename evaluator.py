import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_curve, auc, confusion_matrix, 
                           classification_report, f1_score, precision_recall_curve)
import seaborn as sns
from skimage.metrics import structural_similarity as ssim
import logging

from config import *

logger = logging.getLogger(__name__)

class ModelEvaluator:
    def __init__(self, model, data_loader):
        self.model = model
        self.data_loader = data_loader
        self.threshold = None
        
    def safe_predict(self, images):
        """Безопасное предсказание с обработкой ошибок"""
        try:
            if len(images) == 0:
                return np.array([])
            return self.model.autoencoder.predict(images, verbose=0)
        except Exception as e:
            logger.error(f"Ошибка предсказания: {e}")
            return np.zeros_like(images)
        
    def calculate_reconstruction_error(self, images):
        """Расчет ошибки реконструкции"""
        try:
            reconstructed = self.safe_predict(images)
            
            if len(reconstructed) == 0:
                return {
                    'mse': np.array([]),
                    'mae': np.array([]),
                    'ssim_error': np.array([]),
                    'combined_score': np.array([])
                }
            
            mse = np.mean(np.square(images - reconstructed), axis=(1, 2, 3))
            mae = np.mean(np.abs(images - reconstructed), axis=(1, 2, 3))
            
            # SSIM ошибка
            ssim_scores = []
            for i in range(len(images)):
                try:
                    ssim_val = ssim(images[i], reconstructed[i], 
                                   data_range=1.0, channel_axis=-1)
                    ssim_scores.append(1 - ssim_val)
                except Exception as e:
                    logger.warning(f"Ошибка SSIM для изображения {i}: {e}")
                    ssim_scores.append(1.0)  # Максимальная ошибка
                    
            ssim_error = np.array(ssim_scores)
            
            # Комбинированная оценка (нормализованная)
            mse_norm = (mse - mse.min()) / (mse.max() - mse.min() + 1e-8)
            mae_norm = (mae - mae.min()) / (mae.max() - mae.min() + 1e-8)
            ssim_norm = (ssim_error - ssim_error.min()) / (ssim_error.max() - ssim_error.min() + 1e-8)
            
            combined_score = mse_norm + mae_norm + ssim_norm
            
            return {
                'mse': mse,
                'mae': mae,
                'ssim_error': ssim_error,
                'combined_score': combined_score
            }
            
        except Exception as e:
            logger.error(f"Ошибка расчета reconstruction error: {e}")
            return {
                'mse': np.array([]),
                'mae': np.array([]),
                'ssim_error': np.array([]),
                'combined_score': np.array([])
            }
    
    def find_optimal_threshold(self, normal_dir, anomaly_dir, method='f1'):
        """Поиск оптимального порога"""
        logger.info("Загрузка данных для определения порога...")
        
        try:
            normal_images = self.data_loader.load_images_from_directory(normal_dir)
            anomaly_images = self.data_loader.load_images_from_directory(anomaly_dir)
            
            normal_errors = self.calculate_reconstruction_error(normal_images)
            anomaly_errors = self.calculate_reconstruction_error(anomaly_images)
            
            if len(normal_errors['combined_score']) == 0 or len(anomaly_errors['combined_score']) == 0:
                raise ValueError("Не удалось рассчитать ошибки для определения порога")
            
            normal_scores = normal_errors['combined_score']
            anomaly_scores = anomaly_errors['combined_score']
            
            all_scores = np.concatenate([normal_scores, anomaly_scores])
            all_labels = np.concatenate([np.zeros_like(normal_scores), 
                                       np.ones_like(anomaly_scores)])
            
            if method == 'f1':
                # Максимизация F1-score
                best_threshold = 0
                best_f1 = 0
                
                thresholds = np.linspace(np.min(all_scores), np.max(all_scores), 1000)
                
                for threshold in thresholds:
                    preds = (all_scores > threshold).astype(int)
                    f1 = f1_score(all_labels, preds)
                    if f1 > best_f1:
                        best_f1 = f1
                        best_threshold = threshold
                        
                self.threshold = best_threshold
                logger.info(f"Оптимальный порог (F1-max): {self.threshold:.6f}, F1-score: {best_f1:.4f}")
                
            elif method == 'youden':
                # J-статистика Youden
                fpr, tpr, thresholds = roc_curve(all_labels, all_scores)
                j_scores = tpr - fpr
                best_idx = np.argmax(j_scores)
                self.threshold = thresholds[best_idx]
                logger.info(f"Оптимальный порог (Youden): {self.threshold:.6f}")
            
            return normal_errors, anomaly_errors
            
        except Exception as e:
            logger.error(f"Ошибка определения порога: {e}")
            # Установка порога по умолчанию
            self.threshold = 0.5
            logger.warning(f"Установлен порог по умолчанию: {self.threshold}")
            return {}, {}
    
    def evaluate(self, test_dir, annotations_file):
        """Полная оценка модели"""
        logger.info("Загрузка тестовых данных...")
        
        try:
            test_images_dir = test_dir / 'imgs' if isinstance(test_dir, Path) else Path(test_dir) / 'imgs'
            test_images = self.data_loader.load_images_from_directory(str(test_images_dir))
            
            annotations = self.data_loader.load_annotations(annotations_file)
            
            # Получение предсказаний
            errors = self.calculate_reconstruction_error(test_images)
            scores = errors['combined_score']
            
            if self.threshold is None:
                logger.warning("Порог не установлен, используется значение по умолчанию 0.5")
                self.threshold = 0.5
                
            predictions = (scores > self.threshold).astype(int)
            
            # Подготовка истинных меток
            y_true = []
            image_files = [f for f in annotations.keys()]
            
            for img_file in image_files:
                y_true.append(annotations.get(img_file, 0))
            
            y_true = np.array(y_true)
            
            if len(y_true) != len(predictions):
                logger.error(f"Несоответствие количества меток ({len(y_true)}) и предсказаний ({len(predictions)})")
                # Выравнивание по минимальной длине
                min_len = min(len(y_true), len(predictions))
                y_true = y_true[:min_len]
                predictions = predictions[:min_len]
                scores = scores[:min_len]
            
            # Расчет метрик
            try:
                tn, fp, fn, tp = confusion_matrix(y_true, predictions).ravel()
            except ValueError:
                # Если только один класс присутствует
                tn, fp, fn, tp = 0, 0, 0, 0
                if len(np.unique(y_true)) == 1:
                    if y_true[0] == 0:
                        tn = len(y_true)
                    else:
                        tp = len(y_true)
            
            metrics = {
                'tpr': tp / (tp + fn) if (tp + fn) > 0 else 0,
                'tnr': tn / (tn + fp) if (tn + fp) > 0 else 0,
                'fpr': fp / (fp + tn) if (fp + tn) > 0 else 0,
                'fnr': fn / (fn + tp) if (fn + tp) > 0 else 0,
                'accuracy': (tp + tn) / len(y_true) if len(y_true) > 0 else 0,
                'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
            }
            metrics['f1'] = 2 * (metrics['precision'] * metrics['tpr']) / (metrics['precision'] + metrics['tpr']) if (metrics['precision'] + metrics['tpr']) > 0 else 0
            
            logger.info(f"Результаты оценки: TPR={metrics['tpr']:.4f}, TNR={metrics['tnr']:.4f}")
            
            return metrics, predictions, y_true, scores, errors
            
        except Exception as e:
            logger.error(f"Ошибка оценки модели: {e}")
            return {}, [], [], [], {}