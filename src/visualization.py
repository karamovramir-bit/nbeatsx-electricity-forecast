# -*- coding: utf-8 -*-
"""Визуализация результатов прогнозирования (блок 10 ноутбука v5.ipynb)."""

import os
from datetime import datetime

import matplotlib.pyplot as plt
import seaborn as sns


def visualize_results(df_test_with_pred, mae, rmse, mape, mase, PICTURES_DIR, RUN_DIR):
    """Строит и сохраняет исходные графики результатов прогнозирования."""
    os.makedirs(PICTURES_DIR, exist_ok=True)

    # =============================================================================
    # 10. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ
    # =============================================================================

    if df_test_with_pred is not None and not df_test_with_pred.empty:
        # 10.1 Прогноз vs факт за весь тестовый период
        plt.figure(figsize=(16, 6))
        plt.plot(df_test_with_pred['ds'], df_test_with_pred['y'], label='Факт', linewidth=1, color='blue')
        plt.plot(df_test_with_pred['ds'], df_test_with_pred['y_pred'], label='Прогноз N-BEATSx', linewidth=1, color='red', alpha=0.7)
        plt.title(f'Прогноз электропотребления (янв-май 2025, 1–3 ч)\nMAE={mae:.2f} МВт·ч, RMSE={rmse:.2f} МВт·ч, MAPE={mape:.2f}%, MASE={mase:.3f}')
        plt.xlabel('Дата')
        plt.ylabel('Потребление, МВт·ч')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(PICTURES_DIR, '07_forecast_vs_actual_full_test.png'), dpi=300)
        plt.show()

        # 10.2.1 Первая неделя января
        plot_start = datetime(2025, 1, 1)
        plot_end = datetime(2025, 1, 7, 23, 0, 0)
        plot_df = df_test_with_pred[(df_test_with_pred['ds'] >= plot_start) & (df_test_with_pred['ds'] <= plot_end)]
        plt.figure(figsize=(16, 6))
        plt.plot(plot_df['ds'], plot_df['y'], 'o-', label='Факт', markersize=3, linewidth=1)
        plt.plot(plot_df['ds'], plot_df['y_pred'], 's--', label='Прогноз', markersize=3, linewidth=1)
        plt.title('Прогноз на первую неделю января 2025 (1–3 ч)')
        plt.xlabel('Дата')
        plt.ylabel('Потребление, МВт·ч')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(PICTURES_DIR, '08_1_forecast_week_jan2025.png'), dpi=300)
        plt.show()
    
        # 10.2.2 Первая неделя мая
        plot_start = datetime(2025, 5, 1)
        plot_end = datetime(2025, 5, 7, 23, 0, 0)
        plot_df = df_test_with_pred[(df_test_with_pred['ds'] >= plot_start) & (df_test_with_pred['ds'] <= plot_end)]
        plt.figure(figsize=(16, 6))
        plt.plot(plot_df['ds'], plot_df['y'], 'o-', label='Факт', markersize=3, linewidth=1)
        plt.plot(plot_df['ds'], plot_df['y_pred'], 's--', label='Прогноз', markersize=3, linewidth=1)
        plt.title('Прогноз на первую неделю мая 2025 (1–3 ч)')
        plt.xlabel('Дата')
        plt.ylabel('Потребление, МВт·ч')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(PICTURES_DIR, '08_2_forecast_week_may2025.png'), dpi=300)
        plt.show()

        # 10.3 Остатки
        df_test_with_pred['error'] = df_test_with_pred['y'] - df_test_with_pred['y_pred']
        plt.figure(figsize=(16, 4))
        plt.plot(df_test_with_pred['ds'], df_test_with_pred['error'], color='purple', linewidth=0.5)
        plt.axhline(y=0, color='black', linestyle='--', linewidth=1)
        plt.title('Остатки модели (факт - прогноз, 1–3 ч)')
        plt.xlabel('Дата')
        plt.ylabel('Ошибка, МВт·ч')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(PICTURES_DIR, '09_residuals.png'), dpi=300)
        plt.show()

        # 10.4 Гистограмма ошибок
        plt.figure(figsize=(10, 6))
        sns.histplot(df_test_with_pred['error'], bins=50, kde=True)
        plt.title('Распределение ошибок прогноза (1–3 ч)')
        plt.xlabel('Ошибка, МВт·ч')
        plt.ylabel('Частота')
        plt.axvline(x=0, color='red', linestyle='--')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(PICTURES_DIR, '10_error_distribution.png'), dpi=300)
        plt.show()

        # 10.5 Ошибки по часам
        df_test_with_pred['Hour'] = df_test_with_pred['ds'].dt.hour
        plt.figure(figsize=(12, 6))
        sns.boxplot(data=df_test_with_pred, x='Hour', y='error')
        plt.title('Распределение ошибок прогноза по часам суток (1–3 ч)')
        plt.xlabel('Час дня')
        plt.ylabel('Ошибка, МВт·ч')
        plt.axhline(y=0, color='red', linestyle='--', linewidth=1)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(PICTURES_DIR, '11_error_by_hour.png'), dpi=300)
        plt.show()

        print(f"\nВсе результаты сохранены в папке: {RUN_DIR}")
    else:
        print("Нет данных для визуализации.")
