import logging
import json
from datetime import datetime
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)


class ModelMonitor:
    def __init__(self, monitoring_file="model_monitoring.json"):
        self.monitoring_file = Path(monitoring_file)
        self.monitoring_data = self.load_monitoring_data()

    def load_monitoring_data(self):
        """Загрузка данных мониторинга"""
        if self.monitoring_file.exists():
            try:
                with open(self.monitoring_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Ошибка загрузки данных мониторинга: {e}")

        return {"runs": [], "baseline_metrics": {}}

    def save_monitoring_data(self):
        """Сохранение данных мониторинга"""
        try:
            with open(self.monitoring_file, 'w') as f:
                json.dump(self.monitoring_data, f, indent=2)
        except Exception as e:
            logger.error(f"Ошибка сохранения данных мониторинга: {e}")

    def check_model_degradation(self, current_metrics, baseline_metrics=None):
        """Проверка деградации модели"""
        if baseline_metrics is None:
            baseline_metrics = self.monitoring_data.get("baseline_metrics", {})

        degradation_detected = False

        if 'tpr' in current_metrics and 'tpr' in baseline_metrics:
            tpr_degrade = current_metrics['tpr'] < baseline_metrics['tpr'] - 0.05
            if tpr_degrade:
                logger.warning(f"Деградация TPR: {current_metrics['tpr']:.4f} < {baseline_metrics['tpr'] - 0.05:.4f}")
                degradation_detected = True

        if 'tnr' in current_metrics and 'tnr' in baseline_metrics:
            tnr_degrade = current_metrics['tnr'] < baseline_metrics['tnr'] - 0.05
            if tnr_degrade:
                logger.warning(f"Деградация TNR: {current_metrics['tnr']:.4f} < {baseline_metrics['tnr'] - 0.05:.4f}")
                degradation_detected = True

        # Сохранение текущего запуска
        run_data = {
            "timestamp": datetime.now().isoformat(),
            "metrics": current_metrics,
            "degradation_detected": degradation_detected
        }

        self.monitoring_data["runs"].append(run_data)

        # Сохранение как базовых метрик, если они лучше предыдущих
        if not self.monitoring_data["baseline_metrics"]:
            self.monitoring_data["baseline_metrics"] = current_metrics
        else:
            current_f1 = current_metrics.get('f1', 0)
            baseline_f1 = self.monitoring_data["baseline_metrics"].get('f1', 0)
            if current_f1 > baseline_f1:
                self.monitoring_data["baseline_metrics"] = current_metrics
                logger.info("Обновлены базовые метрики")

        self.save_monitoring_data()

        return degradation_detected

    def get_performance_trend(self):
        """Получение тренда производительности"""
        runs = self.monitoring_data.get("runs", [])
        if len(runs) < 2:
            return "Недостаточно данных для анализа тренда"

        recent_tpr = runs[-1]["metrics"].get("tpr", 0)
        recent_tnr = runs[-1]["metrics"].get("tnr", 0)

        if len(runs) >= 5:
            # Анализ последних 5 запусков
            last_5_tpr = [run["metrics"].get("tpr", 0) for run in runs[-5:]]
            last_5_tnr = [run["metrics"].get("tnr", 0) for run in runs[-5:]]

            tpr_trend = "улучшается" if recent_tpr > np.mean(last_5_tpr) else "ухудшается"
            tnr_trend = "улучшается" if recent_tnr > np.mean(last_5_tnr) else "ухудшается"

            return f"TPR {tpr_trend}, TNR {tnr_trend}"

        return "Недостаточно данных для детального анализа"