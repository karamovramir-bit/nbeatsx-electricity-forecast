# -*- coding: utf-8 -*-
"""Загрузка и первичная проверка исходных почасовых данных."""

import numpy as np
import pandas as pd


def load_data(file_path):
    """Читает Excel и возвращает проверенный датафрейм."""
    df = pd.read_excel(file_path, decimal=',')

    # 1. Проверяем наличие обязательных столбцов.
    numeric_columns = ['Volume', 'Temperature', 'PredCons', 'PredGen', 'Price']
    required_columns = ['Date'] + numeric_columns
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f'Отсутствуют столбцы: {missing_columns}')
    if df.empty:
        raise ValueError('В файле нет данных.')

    # 2. Приводим даты и числовые столбцы к нужным типам.
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    if df['Date'].isna().any():
        raise ValueError('В столбце Date есть пустые или некорректные даты.')

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        if not np.isfinite(df[col]).all():
            raise ValueError(f'В столбце {col} есть пропуски или некорректные числа.')

    # 3. Сортируем данные и проверяем непрерывность почасового ряда.
    df = df.sort_values('Date').reset_index(drop=True)
    if df['Date'].duplicated().any():
        raise ValueError('Обнаружены повторяющиеся даты и время.')

    if not df['Date'].eq(df['Date'].dt.floor('h')).all():
        raise ValueError('Временные отметки должны соответствовать началу часа.')

    intervals = df['Date'].diff().iloc[1:]
    if not intervals.eq(pd.Timedelta(hours=1)).all():
        raise ValueError('Нарушен почасовой интервал: в ряду есть разрывы.')

    # 4. Выводим краткую информацию без раскрытия значений нагрузки.
    print('Данные успешно загружены и проверены.')
    print(f'Количество строк: {len(df)}')
    print(f'Период: {df["Date"].min()} — {df["Date"].max()}')
    print(f'Столбцы: {df.columns.tolist()}')
    print('Почасовой ряд непрерывен. Дубликатов и пропусков в обязательных столбцах нет.')
    return df


# Проверка модуля отдельно от всей программы (запуск из корня проекта).
if __name__ == '__main__':
    df = load_data('data/DataBase.xlsx')
