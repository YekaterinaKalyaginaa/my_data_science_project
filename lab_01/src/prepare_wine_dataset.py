from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.datasets import load_wine


DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

MISSING_RATE = 0.10
RANDOM_STATE = 42

COLUMNS_WITH_MISSING = ["alcohol", "magnesium"]


def main() -> None:
    # Загружаем исходный Wine Dataset из scikit-learn.
    wine = load_wine(as_frame=True)
    df = wine.frame.copy()

    print("Размер исходного датасета:", df.shape)

    print("\nПропуски до внесения изменений:")
    print(df.isna().sum())

    # Создаём генератор случайных чисел с фиксированным seed.
    # Это обеспечивает воспроизводимость результата.
    rng = np.random.default_rng(RANDOM_STATE)

    # Добавляем пропуски в два числовых признака.
    for column in COLUMNS_WITH_MISSING:
        n_missing = int(len(df) * MISSING_RATE)

        missing_indices = rng.choice(
            df.index,
            size=n_missing,
            replace=False,
        )

        df.loc[missing_indices, column] = np.nan

    # Сохраняем подготовленный датасет.
    output_path = DATA_DIR / "wine_dataset.csv"
    df.to_csv(output_path, index=False)

    print("\nПропуски после внесения изменений:")
    print(df.isna().sum())

    print("\nВсего пропусков:", df.isna().sum().sum())
    print(f"\nФайл {output_path} успешно создан!")


if __name__ == "__main__":
    main()