# -*- coding: utf-8 -*-
"""Запуск всех этапов исследования N-BEATSx."""

import logging
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import yaml

from src.data_loader import load_data
from src.eda import run_eda
from src.features import prepare_features
from src.model import prepare_model_data, split_data, train_model
from src.forecasting import run_forecasting
from src.metrics import evaluate_model
from src.visualization import visualize_results


def main():
    # 1. Загрузка конфигурации и настройка окружения
    PROJECT_ROOT = Path(__file__).resolve().parent
    with open(PROJECT_ROOT / 'configs/config.yaml', encoding='utf-8') as file:
        config = yaml.safe_load(file)

    # Отдельная папка для каждого запуска, чтобы не перезаписывать результаты.
    run_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    RUN_DIR = PROJECT_ROOT / config['paths']['results_dir'] / f'run_{run_timestamp}'
    PICTURES_DIR = RUN_DIR / Path(config['paths']['pictures_dir']).name
    RESULTS_DIR = RUN_DIR / 'results'
    PICTURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=config['logging']['level'],
                        filename=RESULTS_DIR / Path(config['logging']['file']).name,
                        encoding='utf-8')
    logging.getLogger('pytorch_lightning').setLevel(logging.WARNING)

    plt.rcParams['font.family'] = 'Palatino Linotype'
    plt.rcParams['font.size'] = 12
    sns.set_style('whitegrid')
    print(f'Результаты будут сохранены в папку: {RUN_DIR}')

    # 2. Загрузка данных
    df = load_data(PROJECT_ROOT / config['paths']['data_file'])

    # 3. Детальный анализ временного ряда (EDA)
    run_eda(df, PICTURES_DIR)

    # 4. Формирование признаков
    df_prepared = prepare_features(df)

    # 5. Подготовка данных для N-BEATSx
    df_nf, available_exog = prepare_model_data(df_prepared, config)

    # 6. Разделение на выборки
    df_train, df_valid, df_test = split_data(df_nf, available_exog, config)

    # 7. Обучение модели
    nf, model_name = train_model(df_train, df_valid, available_exog, config)

    # 8. Итеративное прогнозирование
    df_test_with_pred = run_forecasting(
        nf, df_nf, df_test, available_exog, model_name, config, RESULTS_DIR
    )

    # Не оцениваем модель, если прогноз получен не для всех часов теста.
    if df_test_with_pred is None or df_test_with_pred.empty:
        raise RuntimeError('Прогнозирование не завершено. Оценка отменена.')
    if (len(df_test_with_pred) != len(df_test)
            or not df_test_with_pred['ds'].is_unique
            or set(df_test_with_pred['ds']) != set(df_test['ds'])):
        raise RuntimeError('Прогноз не покрывает весь тестовый период.')

    # 9. Оценка точности
    mae, rmse, mape, mase = evaluate_model(df_test_with_pred, RESULTS_DIR)

    # 10. Визуализация результатов
    visualize_results(df_test_with_pred, mae, rmse, mape, mase,
                      PICTURES_DIR, RUN_DIR)


if __name__ == '__main__':
    main()
