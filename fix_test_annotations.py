# complete_fix.py
from pathlib import Path
import shutil


def diagnose_and_fix():
    """Полная диагностика и исправление структуры данных"""
    print("=== ПОЛНАЯ ДИАГНОСТИКА ДАННЫХ ===")

    # Проверяем все директории
    train_dir = Path("dataset/train")
    proliv_dir = Path("dataset/proliv")
    test_dir = Path("dataset/test/imgs")
    annotation_file = Path("dataset/test/test_annotation.txt")

    print(" Проверка структуры директорий...")
    print(f"Train: {len(list(train_dir.glob('*.*')))} файлов")
    print(f"Proliv: {len(list(proliv_dir.glob('*.*')))} файлов")
    print(f"Test: {len(list(test_dir.glob('*.*')))} файлов")

    # Создаем правильные аннотации для тестовых файлов
    test_files = list(test_dir.glob("*.*"))
    print(f"\n Найдено {len(test_files)} тестовых изображений:")

    annotations = []
    for img_file in test_files:
        filename = img_file.name.lower()

        if 'anomaly' in filename or 'proliv' in filename:
            label = 1
            print(f"   {img_file.name} → АНОМАЛИЯ")
        else:
            label = 0
            print(f"   {img_file.name} → НОРМАЛЬНОЕ")

        annotations.append(f"{img_file.name} {label}")

    # Сохраняем аннотации
    with open(annotation_file, "w", encoding="utf-8") as f:
        for annotation in annotations:
            f.write(annotation + "\n")

    print(f"\n Создано {len(annotations)} аннотаций")

    # Статистика
    normal = sum(1 for a in annotations if a.endswith(" 0"))
    anomaly = sum(1 for a in annotations if a.endswith(" 1"))
    print(f" Нормальные: {normal}, Аномалии: {anomaly}")

    # Проверяем соответствие
    if len(test_files) != len(annotations):
        print(f"  ВНИМАНИЕ: Несоответствие файлов и аннотаций!")
    else:
        print(" Соответствие файлов и аннотаций OK")


def clean_demo_data():
    """Очистка демо-данных и создание правильной структуры"""
    print("\n Очистка демо-данных...")

    # Удаляем старые логи и модели
    files_to_remove = [
        "anomaly_detection.log",
        "saved_models/final_autoencoder.keras",
        "saved_models/final_autoencoder.h5",
        "saved_models/best_autoencoder.h5",
        "saved_models/threshold_config.json",
        "model_monitoring.json"
    ]

    for file_path in files_to_remove:
        path = Path(file_path)
        if path.exists():
            if path.is_file():
                path.unlink()
            else:
                shutil.rmtree(path)
            print(f"  Удален: {file_path}")

    print(" Очистка завершена")


if __name__ == "__main__":
    diagnose_and_fix()
    clean_demo_data()
    print("\n Теперь запустите: python main.py")