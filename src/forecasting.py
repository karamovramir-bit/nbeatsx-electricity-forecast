# -*- coding: utf-8 -*-
# =============================================================================
# 8. ИТЕРАТИВНОЕ ПРОГНОЗИРОВАНИЕ
# =============================================================================

import gc
import os
import time
import warnings

import numpy as np
import pandas as pd
from tqdm import tqdm


def block_forecast_monthly(nf_model, history_df, test_df, horizon, exog_list,
                           model_name, df_nf, step=24, *, future_exog):
    predictions = []
    current_history = history_df.copy().sort_values('ds')
    test_sorted = test_df.sort_values('ds').reset_index(drop=True)

    for i in range(0, len(test_sorted), step):
        block_end = min(i + step, len(test_sorted))
        block_times = test_sorted.loc[i:block_end - 1, 'ds']

        # Проверка непрерывности
        last_hist_time = current_history['ds'].max()
        expected_first = last_hist_time + pd.Timedelta(hours=1)
        if block_times.iloc[0] != expected_first:
            print(f"❌ Разрыв во времени! Последняя история: {last_hist_time}, первый прогноз: {block_times.iloc[0]}")
            return pd.DataFrame(), current_history

        # Формируем futr_block на ПОЛНЫЙ ГОРИЗОНТ (horizon), начиная с первого часа блока
        future_times = pd.date_range(
            start=block_times.iloc[0],
            periods=horizon,
            freq='h'
        )
        # В будущий блок передаются только известные заранее признаки.
        futr_block = df_nf[df_nf['ds'].isin(future_times)][['ds'] + future_exog].copy()
        futr_block = futr_block.sort_values('ds').reset_index(drop=True)
        if not pd.DatetimeIndex(futr_block['ds']).equals(future_times):
            print(f"⚠️ Не хватает данных для прогноза на {horizon} часов от {block_times.iloc[0]}")
            return pd.DataFrame(), current_history
        futr_block['unique_id'] = 1

        # Ограничиваем историю (для скорости). сейчас без ограничений
        recent_history = current_history#.iloc[-20000:]

        # Прогноз на все 24 часа
        # Скрываем только известное предупреждение совместимости PyTorch Lightning.
        # Остальные предупреждения и ошибки не подавляем.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                'ignore',
                message=r'`isinstance\(treespec, LeafSpec\)` is deprecated.*',
                module=r'pytorch_lightning\.utilities\._pytree$'
            )
            forecast = nf_model.predict(
                df=recent_history[['ds', 'y', 'unique_id'] + exog_list],
                futr_df=futr_block
            )

        # Сохраняем все значения прогноза и момент его формирования.
        # origin — последняя известная отметка истории; lead — часы до ds.
        if 'ds' not in forecast.columns:
            forecast = forecast.reset_index()
        if 'ds' not in forecast.columns or model_name not in forecast.columns:
            raise ValueError('В результате модели отсутствуют даты или прогнозы.')
        forecast = forecast.sort_values('ds').reset_index(drop=True)
        if not pd.DatetimeIndex(forecast['ds']).equals(future_times):
            raise ValueError('Даты результата модели не совпадают с прогнозным окном.')
        if not np.isfinite(forecast[model_name].to_numpy(dtype=float)).all():
            raise ValueError('Модель вернула некорректные прогнозы.')
        for j, row in forecast.iterrows():
            predictions.append({'origin': last_hist_time, 'ds': row['ds'],
                                'lead': j + 1, 'y_pred': row[model_name]})

        # Добавляем фактические значения блока в историю
        actual_block = test_sorted.loc[i:block_end - 1, ['ds', 'y', 'unique_id'] + exog_list]
        current_history = pd.concat([current_history, actual_block], ignore_index=True).sort_values('ds')
        gc.collect()

    return pd.DataFrame(predictions), current_history


def run_forecasting(nf, df_nf, df_test, available_exog, model_name, config, RESULTS_DIR):
    # Возвращаем оперативный ряд и все прогнозы внутри тестового периода.
    
    print("\n" + "=" * 50)
    print("ПРОГНОЗИРОВАНИЕ НА ТЕСТОВОМ ПЕРИОДЕ")
    print("=" * 50)

    horizon = config['model']['horizon']
    step = config['forecast']['step']
    if not 1 <= step <= horizon:
        raise ValueError('Шаг прогнозирования должен быть от 1 до horizon.')
    test_start = pd.Timestamp(config['split']['test_start'])
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Начальная история до начала тестового периода
    current_history = df_nf[df_nf['ds'] < test_start].copy().sort_values('ds')
    print(f"Начальная история: с {current_history['ds'].min()} по {current_history['ds'].max()}, всего {len(current_history)} записей")

    all_predictions = []
    error_occurred = False
    total_hours = len(df_test)

    pbar = tqdm(total=total_hours, desc="Общий прогресс", unit="ч",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")

    start_time = time.time()

    # Шаг обновления истории сохраняем: 3 часа.
    # Все 24 прогнозных значения сохраняются без дополнительных вызовов модели.
    for month in range(1, 6):
        month_df = df_test[df_test['ds'].dt.month == month].copy()
        if month_df.empty:
            continue
        month_name = month_df['ds'].iloc[0].strftime('%B')
        month_preds, updated_history = block_forecast_monthly(
            nf_model=nf,
            history_df=current_history,
            test_df=month_df,
            horizon=horizon,
            exog_list=available_exog,
            model_name=model_name,
            df_nf=df_nf,
            step=config['forecast']['step'],
            future_exog=config['future_exogenous_features']
        )
        if month_preds.empty:
            print(f"❌ Ошибка при прогнозировании месяца {month_name}. Выполнение прервано.")
            error_occurred = True
            break
        all_predictions.append(month_preds)
        current_history = updated_history
        pbar.update(len(month_df))
        print(f"✅ {month_name} завершён: {len(month_df)} часов теста, "
              f"{len(month_preds)} прогнозных пар до ограничения по тесту.")

    pbar.close()
    end_time = time.time()
    print(f"\n⏱️ Прогнозирование выполнено за {end_time - start_time:.2f} секунд ({ (end_time - start_time)/60:.2f} минут).")

    if error_occurred or not all_predictions:
        raise RuntimeError('Прогнозирование не завершено. Оценка отменена.')

    # Фактические значения присоединяем только ПОСЛЕ завершения прогнозирования.
    # Даты после конца теста не входят в оценку.
    predictions = pd.concat(all_predictions, ignore_index=True)
    predictions = predictions.merge(df_test[['ds', 'y']], on='ds', how='inner',
                                    validate='many_to_one')
    predictions = predictions.sort_values(['origin', 'lead']).reset_index(drop=True)
    if predictions.duplicated(['origin', 'ds']).any():
        raise ValueError('Повторяется прогноз для одной пары origin и ds.')

    # Проверяем, что ни одна прогнозная пара внутри теста не потеряна.
    test_times = pd.DatetimeIndex(df_test['ds'].sort_values())
    expected = [(t - pd.Timedelta(hours=1), lead)
                for t in test_times[::step]
                for lead in range(1, horizon + 1)
                if t + pd.Timedelta(hours=lead - 1) <= test_times[-1]]
    if list(zip(predictions['origin'], predictions['lead'])) != expected:
        raise ValueError('Неполное покрытие прогнозных окон.')

    predictions['error'] = predictions['y'] - predictions['y_pred']
    predictions['abs_error'] = predictions['error'].abs()
    predictions = predictions[['origin', 'ds', 'lead', 'y', 'y_pred', 'error', 'abs_error']]
    operational = predictions[predictions['lead'] <= step].sort_values('ds').copy()
    if not pd.DatetimeIndex(operational['ds']).equals(test_times):
        raise ValueError('Оперативный прогноз не покрывает весь тестовый период.')

    # Прежний файл сохраняет один прогноз на каждый час; теперь также факт и ошибки.
    operational.to_csv(os.path.join(RESULTS_DIR, 'predictions_full.csv'), index=False)
    predictions.to_csv(os.path.join(RESULTS_DIR, 'predictions_all_horizons.csv'), index=False)
    print(f"\nИтоговое покрытие: {len(operational)} из {len(df_test)} часов теста.")
    print(f"Сохранено прогнозных пар на горизонте 1–{horizon} ч: {len(predictions)}.")
    print(f"Полных прогнозных окон: {(predictions.groupby('origin').size() == horizon).sum()}.")

    # Сохраняем прежний набор столбцов для существующих графиков.
    df_test_with_pred = df_test.merge(operational.drop(columns='y'), on='ds',
                                      validate='one_to_one').sort_values('ds')
    return df_test_with_pred, predictions
