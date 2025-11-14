# final_fix.py
from pathlib import Path


def final_fix_annotations():
    """Финальное исправление аннотаций для ВСЕХ тестовых файлов"""

    test_dir = Path("dataset/test/imgs")
    annotation_file = Path("dataset/test/test_annotation.txt")

    # Получаем файлы в тестовой директории
    all_files = list(test_dir.glob("*.*"))
    print(f" В тестовой директории: {len(all_files)} файлов")

    # Показываем все файлы
    print("\n Список всех файлов в test/imgs:")
    for i, file_path in enumerate(all_files, 1):
        print(f"   {i:2d}. {file_path.name}")

    # Создаем аннотации для файлов
    annotations = []
    for img_file in all_files:
        filename = img_file.name.lower()

        # Определяем класс по имени файла
        if 'anomaly' in filename or 'proliv' in filename:
            label = 1  # аномалия
            print(f"   {img_file.name} → АНОМАЛИЯ (1)")
        else:
            label = 0  # нормальное
            print(f"   {img_file.name} → НОРМАЛЬНОЕ (0)")

        annotations.append(f"{img_file.name} {label}")

    # Сохраняем аннотации для  файлов
    with open(annotation_file, "w", encoding="utf-8") as f:
        for annotation in annotations:
            f.write(annotation + "\n")

    print(f"\n Создано аннотаций: {len(annotations)}")

    # Статистика
    normal = sum(1 for a in annotations if a.endswith(" 0"))
    anomaly = sum(1 for a in annotations if a.endswith(" 1"))
    print(f" Нормальные: {normal}, Аномалии: {anomaly}")

    # Проверка соответствия
    if len(all_files) == len(annotations):
        print(" Соответствие файлов и аннотаций: 100%")
    else:
        print(f"  Несоответствие: {len(all_files)} файлов vs {len(annotations)} аннотаций")


def check_duplicates():
    """Проверка на дубликаты файлов"""
    print("\n=== ПРОВЕРКА ДУБЛИКАТОВ ===")

    test_dir = Path("dataset/test/imgs")
    all_files = list(test_dir.glob("*.*"))

    # Проверяем дубликаты по именам
    file_names = [f.name for f in all_files]
    unique_names = set(file_names)

    if len(file_names) != len(unique_names):
        print(" Обнаружены дубликаты файлов!")
        from collections import Counter
        duplicates = Counter(file_names)
        for name, count in duplicates.items():
            if count > 1:
                print(f"   Дубликат: {name} ({count} раз)")
    else:
        print(" Дубликаты не обнаружены")


if __name__ == "__main__":
    final_fix_annotations()
    check_duplicates()
    print("\n Теперь запустите: python main.py")