# -*- coding: utf-8 -*-
"""Оценка точности прогнозирования (блок 9 ноутбука v5.ipynb)."""

import os
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error as MAE
from sklearn.metrics import mean_absolute_percentage_error as MAPE
from sklearn.metrics import mean_squared_error


def evaluate_model(df_test_with_pred, RESULTS_DIR):
    """Рассчитывает метрики, сохраняет их и анализирует ошибки в мае."""
    # =============================================================================
    # 9. ОЦЕНКА МОДЕЛИ (MAE, RMSE, MAPE, MASE)
    # =============================================================================

    if df_test_with_pred is None or df_test_with_pred.empty:
        print("Нет данных для оценки модели.")
        return None
    else:
        print("\n" + "=" * 50)
        print("ОЦЕНКА ТОЧНОСТИ ПРОГНОЗА")
        print("=" * 50)

        y_true = df_test_with_pred['y'].values
        y_pred = df_test_with_pred['y_pred'].values

        mae = MAE(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = MAPE(y_true, y_pred) * 100

        # Расчёт MASE: наивный сезонный прогноз с лагом 168 часов (недельная сезонность)
        df_test_with_pred['naive'] = df_test_with_pred['y'].shift(168)
        naive_errors = abs(df_test_with_pred['y'] - df_test_with_pred['naive']).dropna()
        mae_naive = naive_errors.mean()
        mase = mae / mae_naive if mae_naive > 0 else np.nan

        print(f"MAE  = {mae:.3f} МВт·ч")
        print(f"RMSE = {rmse:.3f} МВт·ч")
        print(f"MAPE = {mape:.3f} %")
        print(f"MASE = {mase:.3f}")

        if mape < 1.3:
            print("✅ Требование MAPE < 1.3% выполнено!")
        else:
            print("⚠️ Требование MAPE < 1.3% не выполнено, требуется донастройка.")

        # Сохраняем метрики
        os.makedirs(RESULTS_DIR, exist_ok=True)
        metrics_file = os.path.join(RESULTS_DIR, 'metrics.txt')
        with open(metrics_file, 'w', encoding='utf-8') as f:
            f.write(f"MAE  = {mae:.3f} МВт·ч\n")
            f.write(f"RMSE = {rmse:.3f} МВт·ч\n")
            f.write(f"MAPE = {mape:.3f} %\n")
            f.write(f"MASE = {mase:.3f}\n")
            f.write(f"Дата расчёта: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")

        # Помесячные метрики позволяют увидеть, в какие месяцы модель ошибается сильнее,
        # что даёт основу для дальнейшего улучшения (например, для мая).
        print("\nПомесячные метрики:")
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
        plt.title('Ошибки прогноза в мае 2025')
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
