# download_real_data.py
import requests
import zipfile
import os
from pathlib import Path


def download_and_setup_real_data():
    print(" Инструкция :")
    print("   1. Перейдите по ссылке: https://drive.google.com/file/d/1DHuQ3DBsgab6NtZIZfAKUHS2rW3-vmtb/view")
    print("   2. Скачайте архив с данными")
    print("   3. Разархивируйте его в папку 'dataset' в вашем проекте")
    print("   4. Убедитесь, что структура папок соответствует:")
    print()
    print("      dataset/")
    print("      ├── train/          # нормальные изображения (без проливов)")
    print("      │   ├── image1.jpg")
    print("      │   ├── image2.jpg")
    print("      │   └── ...")
    print("      ├── proliv/         # изображения с проливами")
    print("      │   ├── proliv1.jpg")
    print("      │   ├── proliv2.jpg")
    print("      │   └── ...")
    print("      └── test/")
    print("          ├── imgs/       # тестовые изображения")
    print("          │   ├── test1.jpg")
    print("          │   ├── test2.jpg")
    print("          │   └── ...")
    print("          └── test_annotation.txt")
    print()

    # Проверка существующих данных
    check_current_data()


def check_current_data():
    """Проверка текущих данных"""
    print("\n Проверка данных в проекте...")

    # Проверяем наличие директорий
    required_dirs = ["dataset/train", "dataset/proliv", "dataset/test/imgs"]
    missing_dirs = []

    for dir_path in required_dirs:
        if not Path(dir_path).exists():
            missing_dirs.append(dir_path)

    if missing_dirs:
        print(" Отсутствуют необходимые директории:")
        for dir_path in missing_dirs:
            print(f"   - {dir_path}")
        print("\n Создайте недостающие директории или распакуйте архив с данными")
    else:
        print(" Все необходимые директории существуют")

    # Проверяем наличие файлов
    train_files = list(Path("dataset/train").glob("*.*"))
    proliv_files = list(Path("dataset/proliv").glob("*.*"))
    test_files = list(Path("dataset/test/imgs").glob("*.*"))

    print(f"\n Статистика файлов:")
    print(f"   - Train: {len(train_files)} файлов")
    print(f"   - Proliv: {len(proliv_files)} файлов")
    print(f"   - Test: {len(test_files)} файлов")

    # Рекомендации
    if len(train_files) > 0:
        if len(train_files) < 50:
            print("  Мало тренировочных данных. Для хороших результатов нужно >50 изображений")
        else:
            print(" Тренировочных данных достаточно")

    if len(proliv_files) > 0:
        print(" Данные проливов обнаружены")
    else:
        print(" Данные проливов не обнаружены!")

    if len(test_files) > 0:
        print(" Тестовые данные обнаружены")
    else:
        print(" Тестовые данные не обнаружены!")


if __name__ == "__main__":
    download_and_setup_real_data()