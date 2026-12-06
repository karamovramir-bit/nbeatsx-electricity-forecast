# -*- coding: utf-8 -*-
"""Оценка точности прогнозирования (блок 9 ноутбука v5.ipynb)."""

import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error as MAE
from sklearn.metrics import mean_absolute_percentage_error as MAPE
from sklearn.metrics import mean_squared_error


def evaluate_model(df_test_with_pred, df_all_predictions, df_train, RESULTS_DIR):
    """Рассчитывает метрики, сохраняет их и анализирует ошибки в мае."""
    # =============================================================================
    # 9. ОЦЕНКА МОДЕЛИ (MAE, RMSE, MAPE, MASE)
    # =============================================================================

    if df_test_with_pred is None or df_test_with_pred.empty:
        print("Нет данных для оценки модели.")
        return None
    else:
        print("\n" + "=" * 50)
        print("ОЦЕНКА ТОЧНОСТИ ПРОГНОЗА (первые 3 часа)")
        print("=" * 50)

        y_true = df_test_with_pred['y'].values
        y_pred = df_test_with_pred['y_pred'].values

        mae = MAE(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = MAPE(y_true, y_pred) * 100

        # MASE: масштаб ошибки рассчитываем только по обучающей выборке.
        # Сезонный период — 168 часов (одна неделя).
        seasonal_period = 168
        y_train = df_train['y'].to_numpy(dtype=float)
        if len(y_train) <= seasonal_period or not np.isfinite(y_train).all():
            raise ValueError('Недостаточно корректных обучающих данных для MASE.')
        mae_naive = np.mean(np.abs(y_train[seasonal_period:] - y_train[:-seasonal_period]))
        if not np.isfinite(mae_naive) or mae_naive <= 0:
            raise ValueError('MASE не определена: некорректный масштаб сезонной ошибки.')
        mase = mae / mae_naive

        print(f"MAE  = {mae:.3f} МВт·ч")
        print(f"RMSE = {rmse:.3f} МВт·ч")
        print(f"MAPE = {mape:.3f} %")
        print(f"MASE = {mase:.3f}")
        print(f"Масштаб MASE (train, лаг 168 ч) = {mae_naive:.6f} МВт·ч")

        if mape < 1.3:
            print("✅ Требование MAPE < 1.3% выполнено!")
        else:
            print("⚠️ Требование MAPE < 1.3% не выполнено, требуется донастройка.")

        # Один и тот же масштаб MASE используется для всех горизонтов.
        def calculate_metrics(data):
            actual = data['y'].to_numpy(dtype=float)
            predicted = data['y_pred'].to_numpy(dtype=float)
            mae_value = MAE(actual, predicted)
            return {'count': len(data), 'MAE': mae_value,
                    'RMSE': np.sqrt(mean_squared_error(actual, predicted)),
                    'MAPE': MAPE(actual, predicted) * 100,
                    'MASE': mae_value / mae_naive}

        summary = pd.DataFrame([
            {'horizon': '1-3', **calculate_metrics(df_test_with_pred)},
            {'horizon': '1-24', **calculate_metrics(df_all_predictions)}
        ])
        print("\nСравнение горизонтов (MAPE в %):")
        print(summary.to_string(index=False, float_format=lambda v: f'{v:.3f}'))

        # Отдельная оценка каждой заблаговременности, от 1 до 24 часов.
        by_lead = pd.DataFrame([
            {'lead': lead, **calculate_metrics(group)}
            for lead, group in df_all_predictions.groupby('lead')
        ])
        os.makedirs(RESULTS_DIR, exist_ok=True)
        summary.to_csv(os.path.join(RESULTS_DIR, 'metrics_by_horizon.csv'), index=False)
        by_lead.to_csv(os.path.join(RESULTS_DIR, 'metrics_by_lead.csv'), index=False)
        monthly = pd.DataFrame([
            {'horizon': horizon, 'month': str(month), **calculate_metrics(group)}
            for horizon, data in [('1-3', df_test_with_pred), ('1-24', df_all_predictions)]
            for month, group in data.groupby(data['ds'].dt.to_period('M'))
        ])
        monthly.to_csv(os.path.join(RESULTS_DIR, 'metrics_by_month.csv'), index=False)
        metrics_file = os.path.join(RESULTS_DIR, 'metrics.txt')
        with open(metrics_file, 'w', encoding='utf-8') as f:
            f.write('Шаг обновления истории: 3 ч. Горизонт модели: 24 ч.\n')
            f.write(f"Масштаб MASE (train, лаг 168 ч) = {mae_naive:.6f} МВт·ч\n")
            for _, row in summary.iterrows():
                f.write(f"\nГоризонт {row['horizon']} ч; пар: {int(row['count'])}\n")
                f.write(f"MAE  = {row['MAE']:.3f} МВт·ч\n")
                f.write(f"RMSE = {row['RMSE']:.3f} МВт·ч\n")
                f.write(f"MAPE = {row['MAPE']:.3f} %\n")
                f.write(f"MASE = {row['MASE']:.3f}\n")
            f.write(f"\nДата расчёта: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")

        # Помесячные метрики позволяют увидеть, в какие месяцы модель ошибается сильнее,
        # что даёт основу для дальнейшего улучшения (например, для мая).
        print("\nПомесячные метрики (1–3 ч):")
        for month in range(1,6):
            month_data = df_test_with_pred[df_test_with_pred['ds'].dt.month == month]
            if len(month_data) > 0:
                mae_m = MAE(month_data['y'], month_data['y_pred'])
                mape_m = MAPE(month_data['y'], month_data['y_pred']) * 100
                print(f"Месяц {month}: MAE={mae_m:.2f}, MAPE={mape_m:.2f}%")
    
        # Анализ ошибок в мае
        may_data = df_test_with_pred[df_test_with_pred['ds'].dt.month == 5].copy()
        may_data['error'] = may_data['y'] - may_data['y_pred']
        may_data['day'] = may_data['ds'].dt.day
    
        plt.figure(figsize=(14,4))
        plt.plot(may_data['ds'], may_data['error'], marker='o', markersize=3, linestyle='-', linewidth=0.5)
        plt.axhline(y=0, color='black', linestyle='--')
        plt.title('Ошибки прогноза в мае 2025 (1–3 ч)')
        plt.xlabel('Дата')
        plt.ylabel('Ошибка, МВт·ч')
        plt.grid(True, alpha=0.3)
        plt.show()
    
        # Средняя ошибка по дням
        day_errors = may_data.groupby('day')['error'].mean()
        print("Средняя ошибка по дням мая:")
        print(day_errors)

        # Передаём метрики в модуль визуализации результатов.
        return mae, rmse, mape, mase
