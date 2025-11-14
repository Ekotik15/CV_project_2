
from pathlib import Path


def fix_test_annotations():
    """Создание аннотаций для ВСЕХ тестовых изображений"""
    test_dir = Path("dataset/test/imgs")
    annotation_file = Path("dataset/test/test_annotation.txt")

    # Получаем ВСЕ изображения
    image_files = list(test_dir.glob("*.*"))
    print(f"Найдено {len(image_files)} изображений в тестовой директории")

    annotations = []
    for img_file in image_files:
        filename = img_file.name.lower()

        # Определяем класс по имени файла
        if 'anomaly' in filename or 'proliv' in filename:
            label = 1  # аномалия
        else:
            label = 0  # нормальное

        annotations.append(f"{img_file.name} {label}")

    # Сохраняем аннотации для ВСЕХ изображений
    with open(annotation_file, "w", encoding="utf-8") as f:
        for annotation in annotations:
            f.write(annotation + "\n")

    print(f"Создано аннотаций для {len(annotations)} изображений")

    # Статистика
    normal = sum(1 for a in annotations if a.endswith(" 0"))
    anomaly = sum(1 for a in annotations if a.endswith(" 1"))
    print(f"Нормальные: {normal}, Аномалии: {anomaly}")


if __name__ == "__main__":
    fix_test_annotations()