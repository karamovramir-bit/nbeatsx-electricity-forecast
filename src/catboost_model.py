# -*- coding: utf-8 -*-
"""Прямой многошаговый прогноз CatBoost с общей моделью для 24 часов."""
import os
import numpy as np
import pandas as pd


def make_table(history, future, config):
    """Одна строка на заблаговременность; история заканчивается в origin."""
    h = config['model']['horizon']
    w = config['model']['input_size']
    hist_cols = ['y'] + config['historical_exogenous_features']
    if len(history) < w or len(future) != h:
        raise ValueError('Недостаточно данных для окна CatBoost.')
    values = history[hist_cols].tail(w).to_numpy(dtype=np.float32).T.ravel()
    return np.column_stack((np.repeat(values[None, :], h, axis=0),
                            np.arange(1, h+1, dtype=np.float32),
                            future[config['future_exogenous_features']].to_numpy(dtype=np.float32)))


def make_training_data(history, targets, config):
    """Полные окна, цели только внутри заданной выборки."""
    w = config['model']['input_size']
    h = config['model']['horizon']
    step = config['forecast']['step']
    data = pd.concat([history, targets], ignore_index=True)
    start = max(w, len(history))
    starts = np.arange(start, len(data)-h+1, step)
    if not len(starts):
        raise ValueError('Нет полных окон для CatBoost.')
    hist = data[['y'] + config['historical_exogenous_features']].to_numpy(dtype=np.float32)
    future = data[config['future_exogenous_features']].to_numpy(dtype=np.float32)
    y = data['y'].to_numpy(dtype=np.float32)
    width = w*hist.shape[1]+1+future.shape[1]
    X = np.empty((len(starts)*h, width), dtype=np.float32)
    Y = np.empty(len(starts)*h, dtype=np.float32)
    for k, i in enumerate(starts):
        block = slice(k*h, (k+1)*h)
        X[block, :w*hist.shape[1]] = hist[i-w:i].T.ravel()
        X[block, w*hist.shape[1]] = np.arange(1,h+1)
        X[block, w*hist.shape[1]+1:] = future[i:i+h]
        Y[block] = y[i:i+h]
    return X, Y


class CatBoostForecast:
    """Интерфейс predict совместим с существующим rolling-алгоритмом."""
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.models = [model]

    def predict(self, df, futr_df):
        X = make_table(df, futr_df, self.config)
        return pd.DataFrame({'ds': futr_df['ds'].to_numpy(),
                             'CatBoost': self.model.predict(X, thread_count=int(os.environ.get('OMP_NUM_THREADS', '4')))})


def train_catboost(df_train, df_valid, config):
    from catboost import CatBoostRegressor
    print('Подготовка обучающих окон CatBoost...')
    X_train, y_train = make_training_data(df_train.iloc[:0], df_train, config)
    X_valid, y_valid = make_training_data(df_train.tail(config['model']['input_size']), df_valid, config)
    print(f'Train: {X_train.shape}; Validation: {X_valid.shape}')
    model = CatBoostRegressor(iterations=1000, depth=6, learning_rate=0.05,
                              loss_function='MAE', eval_metric='MAE', border_count=64,
                              random_seed=1, thread_count=int(os.environ.get('OMP_NUM_THREADS', '4')),
                              task_type='CPU', allow_writing_files=False, verbose=50)
    model.fit(X_train, y_train, eval_set=(X_valid, y_valid),
              early_stopping_rounds=50, use_best_model=True)
    print(f'Лучшее число деревьев: {model.tree_count_}')
    return CatBoostForecast(model, config), 'CatBoost'
