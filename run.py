# -*- coding: utf-8 -*-
"""Запуск исследования N-BEATSx или CatBoost."""

import argparse
import logging
import os
import time
import sys
import subprocess
from importlib.metadata import version
from datetime import datetime
from pathlib import Path

import psutil
import yaml


def configure_cpu(config):
    """Ограничение вычислительной нагрузки до импорта научных библиотек."""
    percent = config['hardware']['cpu_usage_percent']
    if type(percent) is not int or not 1 <= percent <= 100:
        raise ValueError('hardware.cpu_usage_percent должен быть целым числом от 1 до 100.')

    process = psutil.Process()
    total = os.cpu_count() or 1
    warnings = []
    # Используем доступные процессу CPU, а не предполагаемые номера 0, 1, ...
    try:
        available = process.cpu_affinity()
    except (AttributeError, NotImplementedError, psutil.Error, OSError) as error:
        available = None
        warnings.append(f'CPU affinity недоступна: {error}')

    count = len(available) if available else total
    threads = max(1, count * percent // 100)
    affinity = None
    if available:
        try:
            process.cpu_affinity(available[:threads])
            affinity = process.cpu_affinity()
            if len(affinity) > threads:
                warnings.append('Не удалось полностью применить ограничение CPU affinity.')
        except (AttributeError, NotImplementedError, psutil.Error, OSError, ValueError) as error:
            warnings.append(f'Не удалось установить CPU affinity: {error}')

    # Настройки библиотек должны быть заданы до их импорта.
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = str(threads)

    # Понижаем приоритет процесса, не повышая уже пониженный приоритет.
    try:
        if os.name == 'nt':
            if process.nice() not in (psutil.IDLE_PRIORITY_CLASS,
                                      psutil.BELOW_NORMAL_PRIORITY_CLASS):
                process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        elif process.nice() < 5:
            process.nice(5)
        priority = str(process.nice())
    except (AttributeError, NotImplementedError, psutil.Error, OSError) as error:
        priority = 'не установлен'
        warnings.append(f'Не удалось изменить приоритет: {error}')

    import torch
    torch.set_num_threads(threads)

    lines = [
        f'Всего логических процессоров: {total}',
        f'Доступно до ограничения: {count}',
        f'Настроенная доля логических процессоров: {percent}%',
        f'Выделено вычислительных потоков: {threads}',
        f'Доступные процессоры после ограничения: {affinity if affinity is not None else "не подтверждено"}',
        f'Потоки PyTorch: {torch.get_num_threads()}',
        f'Приоритет процесса: {priority}',
    ]
    lines.extend(f'Предупреждение: {warning}' for warning in warnings)
    report = '\n'.join(lines)
    print(report)
    return report


def main(check_cpu=False, model_type="nbeatsx", without_extra_features=False):
    # 1. Загрузка конфигурации и настройка окружения
    PROJECT_ROOT = Path(__file__).resolve().parent
    with open(PROJECT_ROOT / 'configs/config.yaml', encoding='utf-8') as file:
        config = yaml.safe_load(file)

    # Абляционный эксперимент: исключаем только годовые лаги и майские флаги.
    # Исходная конфигурация на диске и подготовка данных остаются прежними.
    if without_extra_features:
        if model_type != 'nbeatsx':
            raise ValueError('Абляционный эксперимент предусмотрен только для N-BEATSx.')
        extra_features = {'lag_1year', 'lag_2year', 'may_day1', 'may_day9',
                          'may_mid_holidays', 'may_pre_holiday', 'may_post_holiday'}
        if not extra_features.issubset(config['future_exogenous_features']):
            raise ValueError('В исходной конфигурации отсутствуют дополнительные признаки.')
        config['future_exogenous_features'] = [
            name for name in config['future_exogenous_features']
            if name not in extra_features
        ]
        print('Абляционный эксперимент N-BEATSx: без годовых лагов и майских флагов.')

    if config['forecast']['step'] != 3 or config['model']['horizon'] != 24:
        raise ValueError('Для согласованного эксперимента требуется шаг 3 ч и горизонт 24 ч.')

    cpu_report = configure_cpu(config)
    if check_cpu:
        return

    # Импорт после настройки CPU и вычислительных потоков.
    import matplotlib.pyplot as plt
    import seaborn as sns

    from src.data_loader import load_data
    from src.eda import run_eda
    from src.features import prepare_features
    from src.model import prepare_model_data, split_data, train_model
    from src.forecasting import run_forecasting
    from src.metrics import evaluate_model
    from src.visualization import visualize_results

    # Отдельная папка для каждого запуска, чтобы не перезаписывать результаты.
    run_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if model_type == 'catboost':
        run_name = f'run_catboost_{run_timestamp}'
    elif without_extra_features:
        run_name = f'run_nbeatsx_without_extra_{run_timestamp}'
    else:
        run_name = f'run_{run_timestamp}'
    RUN_DIR = PROJECT_ROOT / config['paths']['results_dir'] / run_name
    PICTURES_DIR = RUN_DIR / Path(config['paths']['pictures_dir']).name
    RESULTS_DIR = RUN_DIR / 'results'
    PICTURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "cpu_resources.txt").write_text(cpu_report + "\n", encoding="utf-8")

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
    if model_type == "nbeatsx":
        run_eda(df, PICTURES_DIR)

    # 4. Формирование признаков
    df_prepared = prepare_features(df)

    # 5. Общая подготовка данных для обеих моделей
    df_nf, available_exog = prepare_model_data(df_prepared, config)

    # 6. Разделение на выборки
    df_train, df_valid, df_test = split_data(df_nf, available_exog, config)

    # 7. Обучение модели
    start = time.perf_counter()
    if model_type == "catboost":
        from src.catboost_model import train_catboost
        nf, model_name = train_catboost(df_train, df_valid, config)
    else:
        nf, model_name = train_model(df_train, df_valid, available_exog, config)

    training_seconds = time.perf_counter() - start

    # 8. Итеративное прогнозирование
    start = time.perf_counter()
    df_test_with_pred, df_all_predictions = run_forecasting(
        nf, df_nf, df_test, available_exog, model_name, config, RESULTS_DIR
    )

    forecasting_seconds = time.perf_counter() - start

    # Время этапов включает служебные операции, но не EDA и графики.
    (RESULTS_DIR / 'computational_costs.txt').write_text(
        f'Обучение, этап целиком (с): {training_seconds:.3f}\n'
        f'Прогнозирование и сохранение CSV (с): {forecasting_seconds:.3f}\n'
        f'Сумма (с): {training_seconds + forecasting_seconds:.3f}\n'
        f'Количество вызовов прогноза: {df_all_predictions["origin"].nunique()}\n',
        encoding='utf-8')
    (RESULTS_DIR / 'config_used.yaml').write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
    packages = ['neuralforecast', 'torch', 'pandas', 'numpy', 'scikit-learn']
    if model_type == 'catboost':
        packages.append('catboost')
        (RESULTS_DIR / 'catboost_params.txt').write_text(str(nf.model.get_all_params()), encoding='utf-8')
    # Фиксируем версию кода, если Git доступен в текущем окружении.
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                         cwd=PROJECT_ROOT, text=True).strip()
        changes = subprocess.check_output(['git', 'status', '--porcelain'],
                                          cwd=PROJECT_ROOT, text=True).strip()
        git_info = f'Git: {commit}; незакоммиченные изменения: {"да" if changes else "нет"}'
    except (OSError, subprocess.CalledProcessError):
        git_info = 'Git: версия не определена в текущем окружении'
    (RESULTS_DIR / 'environment.txt').write_text(
        f'Модель: {model_name}\nPython: {sys.version}\n'
        + '\n'.join(f'{name}: {version(name)}' for name in packages)
        + f'\nSeed модели: {getattr(nf.models[0], "random_seed_", getattr(nf.models[0], "random_seed", "не установлен"))}\n'
        + f'Train: {len(df_train)}; Valid: {len(df_valid)}; Test: {len(df_test)}\n'
        + git_info + '\n',
        encoding='utf-8')

    # Не оцениваем модель, если прогноз получен не для всех часов теста.
    if df_test_with_pred is None or df_test_with_pred.empty:
        raise RuntimeError('Прогнозирование не завершено. Оценка отменена.')
    if (len(df_test_with_pred) != len(df_test)
            or not df_test_with_pred['ds'].is_unique
            or set(df_test_with_pred['ds']) != set(df_test['ds'])):
        raise RuntimeError('Прогноз не покрывает весь тестовый период.')

    # 9. Оценка точности
    mae, rmse, mape, mase = evaluate_model(df_test_with_pred, df_all_predictions, df_train, RESULTS_DIR)

    # 10. Визуализация результатов
    if model_type == "nbeatsx":
        visualize_results(df_test_with_pred, mae, rmse, mape, mase,
                          PICTURES_DIR, RUN_DIR)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Запуск исследования N-BEATSx или CatBoost')
    parser.add_argument('--check-cpu', action='store_true',
                        help='Проверить ограничение CPU без загрузки данных и обучения')
    parser.add_argument('--model', choices=['nbeatsx', 'catboost'], default='nbeatsx')
    parser.add_argument('--without-extra-features', action='store_true',
                        help='N-BEATSx без годовых лагов и майских флагов')
    args = parser.parse_args()
    if args.without_extra_features and args.model != 'nbeatsx':
        parser.error('--without-extra-features доступен только для N-BEATSx')
    main(check_cpu=args.check_cpu, model_type=args.model,
         without_extra_features=args.without_extra_features)
