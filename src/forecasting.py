# -*- coding: utf-8 -*-
# =============================================================================
# 8. ИТЕРАТИВНОЕ ПРОГНОЗИРОВАНИЕ
# =============================================================================

import gc
import os
import time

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
        forecast = nf_model.predict(
            df=recent_history[['ds', 'y', 'unique_id'] + exog_list],
            futr_df=futr_block
        )

        # Извлекаем только первые step значений
        if model_name in forecast.columns:
            pred_series = forecast[model_name]
            if len(pred_series) >= step:
                for j, t in enumerate(block_times):
                    predictions.append({'ds': t, 'y_pred': pred_series.iloc[j]})
            else:
                print(f"Длина прогноза ({len(pred_series)}) меньше шага блока ({step})")
                return pd.DataFrame(), current_history
        else:
            print(f"Не найдена колонка {model_name}. Доступны: {forecast.columns.tolist()}")
            return pd.DataFrame(), current_history

        # Добавляем фактические значения блока в историю
        actual_block = test_sorted.loc[i:block_end - 1, ['ds', 'y', 'unique_id'] + exog_list]
        current_history = pd.concat([current_history, actual_block], ignore_index=True).sort_values('ds')
        gc.collect()

    return pd.DataFrame(predictions), current_history


def run_forecasting(nf, df_nf, df_test, available_exog, model_name, config, RESULTS_DIR):
    # Параметры и данные передаются из основной программы.
    
    print("\n" + "=" * 50)
    print("ПРОГНОЗИРОВАНИЕ НА ТЕСТОВОМ ПЕРИОДЕ")
    print("=" * 50)

    horizon = config['model']['horizon']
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

    # Шаг 3 (прогноз каждые 3 часа) выбран как компромисс между точностью и скоростью:
    # история обновляется 8 раз в сутки, что значительно лучше, чем раз в сутки,
    # но при этом число вызовов модели остаётся приемлемым (~1200).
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
        pbar.update(len(month_preds))
        print(f"✅ {month_name} завершён, получено {len(month_preds)} прогнозов.")

    pbar.close()
    end_time = time.time()
    print(f"\n⏱️ Прогнозирование выполнено за {end_time - start_time:.2f} секунд ({ (end_time - start_time)/60:.2f} минут).")

    if not error_occurred:
        predictions_df = pd.concat(all_predictions, ignore_index=True).sort_values('ds')
        df_test_with_pred = df_test.merge(predictions_df, on='ds', how='inner')
        pred_file = os.path.join(RESULTS_DIR, 'predictions_full.csv')
        predictions_df.to_csv(pred_file, index=False)
        print(f"\n💾 Прогнозы сохранены в файл {pred_file}")
    else:
        df_test_with_pred = None

    print(f"\n🎯 Итоговое покрытие: {len(df_test_with_pred) if df_test_with_pred is not None else 0} из {len(df_test)} часов теста.")

    return df_test_with_pred
