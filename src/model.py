# -*- coding: utf-8 -*-
"""Подготовка выборок и обучение модели N-BEATSx."""

import logging
import threading
import time

import pandas as pd
from tqdm import tqdm


def prepare_model_data(df_prepared, config):
    # 5. ПОДГОТОВКА ДАННЫХ ДЛЯ N-BEATSx
    # Список экзогенных признаков должен включать только те колонки,
    # которые реально созданы в функции prepare_features.
    # После исправлений все имена соответствуют данным.
    exogenous_features = config['exogenous_features']
    available_exog = [f for f in exogenous_features if f in df_prepared.columns]
    print(f"\nИспользуемые экзогенные признаки: {available_exog}")

    df_nf = df_prepared[['Date', 'Volume'] + available_exog].copy()
    df_nf = df_nf.rename(columns={'Volume': 'y', 'Date': 'ds'})
    df_nf['unique_id'] = 1
    df_nf['ds'] = pd.to_datetime(df_nf['ds'])
    df_nf = df_nf.sort_values('ds').reset_index(drop=True)

    print("\nДанные для N-BEATSx:")
    print(df_nf.head())
    print(f"Диапазон дат: {df_nf['ds'].min()} -> {df_nf['ds'].max()}")

    return df_nf, available_exog


def split_data(df_nf, available_exog, config):
    # 6. РАЗДЕЛЕНИЕ НА ВЫБОРКИ
    # Даты берём из config.yaml вместо записи непосредственно в коде.
    train_end = pd.Timestamp(config['split']['train_end'])
    valid_end = pd.Timestamp(config['split']['valid_end'])
    test_start = pd.Timestamp(config['split']['test_start'])
    test_end = pd.Timestamp(config['split']['test_end'])

    df_train = df_nf[df_nf['ds'] <= train_end].copy()
    df_valid = df_nf[(df_nf['ds'] > train_end) & (df_nf['ds'] <= valid_end)].copy()
    df_test = df_nf[(df_nf['ds'] >= test_start) & (df_nf['ds'] <= test_end)].copy()

    print("\n" + "=" * 50)
    print("РАЗДЕЛЕНИЕ ДАННЫХ")
    print("=" * 50)
    print(f"Train: {len(df_train)} записей (до {train_end})")
    print(f"Valid: {len(df_valid)} записей ({valid_end.year})")
    print(f"Test:  {len(df_test)} записей (с {test_start} по {test_end})")

    assert df_train['ds'].max() < df_valid['ds'].min()
    assert df_valid['ds'].max() < df_test['ds'].min()

    # Проверка наличия экзогенных признаков в тестовом периоде
    print("\nПроверка тестовых данных на пропуски:")
    for col in available_exog:
        missing = df_test[col].isnull().sum()
        if missing > 0:
            print(f"⚠️ В колонке '{col}' пропущено {missing} значений ({missing/len(df_test)*100:.1f}%)")
        else:
            print(f"✅ Колонка '{col}' не содержит пропусков")

    return df_train, df_valid, df_test


def train_model(df_train, df_valid, available_exog, config):
    # 7. ОБУЧЕНИЕ МОДЕЛИ N-BEATSx (с индикатором выполнения)
    from neuralforecast import NeuralForecast
    from neuralforecast.models import NBEATSx
    from neuralforecast.losses.pytorch import MAE as MAE_torch

    logging.getLogger('pytorch_lightning').setLevel(logging.WARNING)

    # Гиперпараметры из config.yaml (значения исходного ноутбука).
    params = config['model']
    horizon = params['horizon']
    input_size = params['input_size']
    if params['loss'].lower() != 'mae':
        raise ValueError('В исходной модели реализована только функция потерь MAE.')

    model = NBEATSx(
        h=horizon,
        input_size=input_size,
        loss=MAE_torch(),
        scaler_type=params['scaler_type'],
        max_steps=params['max_steps'],
        val_check_steps=params['val_check_steps'],
        early_stop_patience_steps=params['early_stop_patience_steps'],
        futr_exog_list=available_exog,
        hist_exog_list=[],
        stat_exog_list=[],
        stack_types=params['stack_types'],
        n_blocks=params['n_blocks'],
        mlp_units=params['mlp_units'],
        n_harmonics=params['n_harmonics'],
        n_polynomials=params['n_polynomials'],
        alias='NBEATSx',
        # Отключаем встроенные прогресс-бары (чтобы не было спама)
        enable_progress_bar=False,
        logger=False,
        enable_model_summary=False
    )

    nf = NeuralForecast(models=[model], freq='H')

    # Ошибку обучения передаём в основной поток, чтобы не сообщить об успехе ошибочно.
    training_errors = []

    # Функция, которая будет выполняться в отдельном потоке
    def fit_model():
        try:
            # Вызов из исходного ноутбука сохранён для воспроизведения.
            # Валидация на 2024 год требует отдельной проверки методики.
            nf.fit(df=df_train, val_size=len(df_valid))
        except Exception as error:
            training_errors.append(error)

    print("Начало обучения...")
    start_time = time.time()

    # Запускаем обучение в фоновом потоке
    train_thread = threading.Thread(target=fit_model)
    train_thread.start()

    # Пока обучение идёт, показываем индикатор (таймер)
    with tqdm(total=None, desc="Обучение модели", bar_format="{desc}: {elapsed}") as pbar:
        while train_thread.is_alive():
            pbar.update(0)          # обновляем отображение времени
            time.sleep(0.1)         # небольшая пауза, чтобы не нагружать процессор

    train_thread.join()              # дожидаемся завершения потока
    if training_errors:
        raise training_errors[0]
    end_time = time.time()

    print(f"Обучение завершено за {end_time - start_time:.2f} секунд.")
    model_name = 'NBEATSx'
    return nf, model_name


# Самостоятельная проверка модуля без запуска EDA и прогнозирования.
if __name__ == '__main__':
    import argparse
    from pathlib import Path
    import yaml
    from data_loader import load_data
    from features import prepare_features

    parser = argparse.ArgumentParser(description='Подготовка данных и обучение N-BEATSx')
    parser.add_argument('--prepare-only', action='store_true',
                        help='Проверить подготовку данных без обучения')
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    with open(project_root / 'configs/config.yaml', encoding='utf-8') as file:
        config = yaml.safe_load(file)

    df = load_data(project_root / config['paths']['data_file'])
    df = prepare_features(df)
    df_nf, available_exog = prepare_model_data(df, config)
    df_train, df_valid, df_test = split_data(df_nf, available_exog, config)

    if args.prepare_only:
        print('Подготовка данных завершена. Обучение не запускалось.')
    else:
        nf, model_name = train_model(df_train, df_valid, available_exog, config)
