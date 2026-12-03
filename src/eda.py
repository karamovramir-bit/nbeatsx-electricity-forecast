# -*- coding: utf-8 -*-
"""Детальный анализ временного ряда (EDA)."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


def run_eda(df, PICTURES_DIR):
    """Выполняет исходный блок EDA и сохраняет графики."""
    os.makedirs(PICTURES_DIR, exist_ok=True)

    # Настройки оформления из блока № 1 исходного ноутбука.
    plt.rcParams['font.family'] = 'Palatino Linotype'
    plt.rcParams['font.size'] = 12
    sns.set_style("whitegrid")

    # =============================================================================
    # 3. ДЕТАЛЬНЫЙ АНАЛИЗ ВРЕМЕННОГО РЯДА (EDA)
    # =============================================================================

    print("\n" + "=" * 50)
    print("ДЕТАЛЬНЫЙ АНАЛИЗ ВРЕМЕННОГО РЯДА")
    print("=" * 50)

    # График всего ряда
    plt.figure(figsize=(16, 5))
    plt.plot(df['Date'], df['Volume'], linewidth=0.5, color='navy')
    plt.title('Динамика электропотребления за весь период')
    plt.xlabel('Дата')
    plt.ylabel('Потребление, МВт·ч')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PICTURES_DIR, '01_full_timeseries.png'), dpi=300)
    plt.show()

    # График за 2024 год
    df_2024 = df[df['Date'].dt.year == 2024].copy()
    plt.figure(figsize=(16, 5))
    plt.plot(df_2024['Date'], df_2024['Volume'], linewidth=0.8, color='green')
    plt.title('Электропотребление в 2024 году')
    plt.xlabel('Дата')
    plt.ylabel('Потребление, МВт·ч')
    plt.tight_layout()
    plt.savefig(os.path.join(PICTURES_DIR, '02_seasonality_2024.png'), dpi=300)
    plt.show()

    # Добавление временных признаков для EDA
    df_analysis = df.copy()
    df_analysis['Hour'] = df_analysis['Date'].dt.hour
    df_analysis['Weekday'] = df_analysis['Date'].dt.weekday
    df_analysis['Month'] = df_analysis['Date'].dt.month
    df_analysis['Year'] = df_analysis['Date'].dt.year

    # Суточная сезонность
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=df_analysis, x='Hour', y='Volume')
    plt.title('Распределение потребления по часам суток')
    plt.tight_layout()
    plt.savefig(os.path.join(PICTURES_DIR, '03_hourly_boxplot.png'), dpi=300)
    plt.show()

    # Недельная сезонность
    weekday_names = ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс']
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=df_analysis, x='Weekday', y='Volume')
    plt.xticks(ticks=range(7), labels=weekday_names)
    plt.title('Распределение потребления по дням недели')
    plt.tight_layout()
    plt.savefig(os.path.join(PICTURES_DIR, '04_weekly_boxplot.png'), dpi=300)
    plt.show()

    # Корреляционная матрица
    corr_features = ['Volume', 'Temperature', 'Hour', 'Weekday', 'Month', 'Year', 'PredCons', 'PredGen', 'Price']
    corr_features = [f for f in corr_features if f in df_analysis.columns]
    plt.figure(figsize=(12, 10))
    corr_matrix = df_analysis[corr_features].corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Матрица корреляций признаков')
    plt.tight_layout()
    plt.savefig(os.path.join(PICTURES_DIR, '05_correlation_matrix.png'), dpi=300)
    plt.show()

    print("\nКорреляции с Volume:")
    print(corr_matrix['Volume'].sort_values(ascending=False))

    # Тест на стационарность
    print("\nТест на стационарность (ADF):")
    adf_result = adfuller(df['Volume'].dropna())
    print(f'ADF Statistic: {adf_result[0]:.6f}, p-value: {adf_result[1]:.6f}')
    if adf_result[1] <= 0.05:
        print("✅ Ряд стационарен")
    else:
        print("❌ Ряд нестационарен")

    # ACF и PACF для 2024 года
    series_2024 = df_2024.set_index('Date')['Volume']
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    plot_acf(series_2024, lags=48, ax=ax1)
    plot_pacf(series_2024, lags=48, ax=ax2)
    plt.tight_layout()
    plt.savefig(os.path.join(PICTURES_DIR, '06_acf_pacf.png'), dpi=300)
    plt.show()


# Самостоятельный запуск модуля без обучения модели.
if __name__ == '__main__':
    import yaml
    from data_loader import load_data

    project_root = Path(__file__).resolve().parent.parent
    with open(project_root / 'configs/config.yaml', encoding='utf-8') as file:
        config = yaml.safe_load(file)

    df = load_data(project_root / config['paths']['data_file'])
    run_eda(df, project_root / config['paths']['pictures_dir'])
