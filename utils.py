import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, auc
import logging

from config import *

logger = logging.getLogger(__name__)


class Visualizer:
    @staticmethod
    def plot_training_history(history):
        """Визуализация истории обучения"""
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

            ax1.plot(history['loss'], label='Training Loss')
            ax1.plot(history['val_loss'], label='Validation Loss')
            ax1.set_title('Model Loss')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.legend()

            if 'mae' in history:
                ax2.plot(history['mae'], label='Training MAE')
                ax2.plot(history['val_mae'], label='Validation MAE')
                ax2.set_title('Model MAE')
                ax2.set_xlabel('Epoch')
                ax2.set_ylabel('MAE')
                ax2.legend()

            plt.tight_layout()
            plt.savefig(RESULTS_DIR / 'training_history.png', dpi=300, bbox_inches='tight')
            plt.show()
            logger.info("✓ График обучения сохранен")
        except Exception as e:
            logger.error(f"Ошибка визуализации истории обучения: {e}")

    @staticmethod
    def plot_error_distribution(normal_scores, anomaly_scores, threshold):
        """Визуализация распределения ошибок"""
        try:
            plt.figure(figsize=(12, 4))

            plt.subplot(1, 2, 1)
            plt.hist(normal_scores, bins=50, alpha=0.7, label='Нормальные', color='green')
            plt.hist(anomaly_scores, bins=50, alpha=0.7, label='Аномалии', color='red')
            plt.axvline(threshold, color='black', linestyle='--', label=f'Порог: {threshold:.4f}')
            plt.xlabel('Ошибка реконструкции')
            plt.ylabel('Частота')
            plt.legend()
            plt.title('Распределение ошибок')

            plt.subplot(1, 2, 2)
            # ROC curve
            all_scores = np.concatenate([normal_scores, anomaly_scores])
            all_labels = np.concatenate([np.zeros_like(normal_scores),
                                         np.ones_like(anomaly_scores)])
            fpr, tpr, _ = roc_curve(all_labels, all_scores)
            roc_auc = auc(fpr, tpr)

            plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curve')
            plt.legend(loc="lower right")

            plt.tight_layout()
            plt.savefig(RESULTS_DIR / 'error_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
            logger.info("✓ График распределения ошибок сохранен")
        except Exception as e:
            logger.error(f"Ошибка визуализации распределения ошибок: {e}")