#!/usr/bin/env python3

import os
import sys
import logging
import traceback
from pathlib import Path

# Настройка логирования (ТОЛЬКО ОДИН РАЗ!)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('anomaly_detection.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

# Добавление текущей директории в путь
sys.path.append(os.path.dirname(__file__))

from data_loader import DataLoader
from model import Autoencoder
from trainer import ModelTrainer
from evaluator import ModelEvaluator
from utils import Visualizer
from config import *
from monitoring import ModelMonitor


def main():
    try:
        logger.info("=== ЗАПУСК СИСТЕМЫ ДЕТЕКЦИИ АНОМАЛИЙ ===")

        # Валидация структуры данных
        data_loader = DataLoader()
        data_loader.validate_dataset_structure()

        # Инициализация компонентов
        autoencoder = Autoencoder()
        monitor = ModelMonitor()

        # 1. Построение и обучение модели
        logger.info("=== ОБУЧЕНИЕ АВТОЭНКОДЕРА ===")
        autoencoder.build_model()
        autoencoder.compile_model()

        trainer = ModelTrainer(autoencoder, data_loader)
        history = trainer.train(TRAIN_DIR)

        if trainer.history:
            Visualizer.plot_training_history(trainer.history)

        # 2. Определение порога
        logger.info("=== ОПРЕДЕЛЕНИЕ ПОРОГА ===")
        evaluator = ModelEvaluator(autoencoder, data_loader)
        normal_errors, anomaly_errors = evaluator.find_optimal_threshold(
            TRAIN_DIR, PROLIV_DIR, method='f1'
        )

        # Визуализация распределения ошибок
        if normal_errors and anomaly_errors:
            Visualizer.plot_error_distribution(
                normal_errors['combined_score'],
                anomaly_errors['combined_score'],
                evaluator.threshold
            )

        # 3. Оценка на тестовых данных
        logger.info("=== ТЕСТИРОВАНИЕ ===")
        metrics, predictions, y_true, scores, errors = evaluator.evaluate(
            TEST_DIR, TEST_ANNOTATIONS
        )

        # Вывод результатов
        logger.info("\n" + "=" * 50)
        logger.info("ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ")
        logger.info("=" * 50)
        logger.info(f"True Positive Rate (Recall): {metrics['tpr']:.4f}")
        logger.info(f"True Negative Rate (Specificity): {metrics['tnr']:.4f}")
        logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"F1-Score: {metrics['f1']:.4f}")
        logger.info("=" * 50)

        # Проверка требований
        if metrics['tpr'] >= 0.95 and metrics['tnr'] >= 0.95:
            logger.info("Требования ВЫПОЛНЕНЫ! (TPR и TNR ≥ 95%)")
        else:
            logger.warning(" Требования не выполнены")
            logger.warning(f"Необходимо: TPR ≥ 95% (сейчас {metrics['tpr']:.2%})")
            logger.warning(f"Необходимо: TNR ≥ 95% (сейчас {metrics['tnr']:.2%})")

        # Мониторинг качества модели
        baseline_metrics = {'tpr': 0.95, 'tnr': 0.95}
        if monitor.check_model_degradation(metrics, baseline_metrics):
            logger.error(" Обнаружена деградация модели!")

        # Сохранение модели
        try:

            autoencoder.autoencoder.save(MODEL_DIR / 'final_autoencoder.keras')
            logger.info(f"Модель сохранена в {MODEL_DIR / 'final_autoencoder.keras'}")
        except:

            autoencoder.autoencoder.save(MODEL_DIR / 'final_autoencoder.h5')
            logger.info(f"Модель сохранена в {MODEL_DIR / 'final_autoencoder.h5'}")

        # Сохранение порога
        threshold_data = {
            'threshold': float(evaluator.threshold) if evaluator.threshold is not None else 0.5,
            'metrics': {k: float(v) for k, v in metrics.items()},
            'normal_mean': float(normal_errors['combined_score'].mean()) if normal_errors and 'combined_score' in normal_errors else 0.0,
            'anomaly_mean': float(anomaly_errors['combined_score'].mean()) if anomaly_errors and 'combined_score' in anomaly_errors else 0.0
        }

        import json
        with open(MODEL_DIR / 'threshold_config.json', 'w') as f:
            json.dump(threshold_data, f, indent=2)

        logger.info("Конфигурация порога сохранена")

    except Exception as e:
        logger.error(f"Критическая ошибка выполнения: {e}")
        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()