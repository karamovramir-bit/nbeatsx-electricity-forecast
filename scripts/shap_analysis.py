# -*- coding: utf-8 -*-
"""Групповая интерпретация N-BEATSx: NeuralForecast 3.1.4 + Captum."""
import argparse
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def as_array(value):
    """Преобразуем тензор в NumPy."""
    import numpy as np
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float)


def make_feature_masks(inputs, input_size, horizon, n_future, n_hist):
    """Один номер группы для всей траектории; y и маска имеют общий номер 0."""
    import torch
    expected = ((1, input_size, 1), (1, input_size, 1),
                (1, input_size + horizon, n_future), (1, input_size, n_hist))
    if not isinstance(inputs, tuple) or tuple(tuple(x.shape) for x in inputs) != expected:
        raise ValueError(f'Неожиданная форма входов Captum; ожидается {expected}.')
    load, mask, future, historical = inputs
    fmask = torch.arange(1, 1 + n_future, device=future.device, dtype=torch.long).view(1, 1, -1)
    hmask = torch.arange(1 + n_future, 1 + n_future + n_hist,
                         device=historical.device, dtype=torch.long).view(1, 1, -1)
    return (torch.zeros_like(load, dtype=torch.long), torch.zeros_like(mask, dtype=torch.long),
            fmask.expand_as(future).contiguous(), hmask.expand_as(historical).contiguous())


def grouped_explain(nf, history, future, lead, input_size, horizon, n_future, n_hist):
    """NeuralForecast 3.1.4 вызывает attribute(inputs) без настройки feature_mask.
    На время одного explain дополняем только этот вызов; исходники пакета не меняем.
    """
    from captum.attr import ShapleyValueSampling
    original = ShapleyValueSampling.attribute
    calls = 0

    def grouped_attribute(self, inputs, *args, **kwargs):
        nonlocal calls
        if args or kwargs:
            raise RuntimeError('Изменился внутренний интерфейс NeuralForecast; требуется проверка.')
        masks = make_feature_masks(inputs, input_size, horizon, n_future, n_hist)
        calls += 1
        return original(self, inputs, feature_mask=masks, n_samples=25,
                        perturbations_per_eval=1, show_progress=False)

    # Контекст восстанавливает исходный метод и при исключении.
    with patch.object(ShapleyValueSampling, 'attribute', grouped_attribute):
        prediction, explanations = nf.explain(
            df=history, futr_df=future, horizons=[lead - 1], outputs=[0],
            explainer='ShapleyValueSampling', verbose=False)
    if calls != 1:
        raise RuntimeError(f'Ожидался один вызов Captum, получено {calls}.')
    return prediction, explanations


def aggregate(explanation, future_names, historical_names, input_size, horizon):
    """Captum повторяет групповой вклад для всех членов группы.
    Проверяем их равенство и берём ОДНО значение, не сумму.
    """
    import numpy as np
    shapes = {
        'insample': (1, 1, 1, 1, input_size, 2),
        'futr_exog': (1, 1, 1, 1, input_size + horizon, len(future_names)),
        'hist_exog': (1, 1, 1, 1, input_size, len(historical_names)),
        'baseline_predictions': (1, 1, 1, 1),
    }
    raw = {}
    for key, shape in shapes.items():
        raw[key] = as_array(explanation[key])
        if raw[key].shape != shape or not np.isfinite(raw[key]).all():
            raise ValueError(f'{key}: форма {raw[key].shape}, ожидается {shape}; проверяем также конечность.')

    def group_value(values):
        first = float(values.flat[0])
        if not np.allclose(values, first, atol=1e-5, rtol=1e-6):
            raise ValueError('Внутри группы обнаружены разные значения: проверь feature_mask.')
        return first

    groups = {'Load_history': group_value(raw['insample'][0, 0, 0, 0])}
    groups.update({name: group_value(raw['futr_exog'][0, 0, 0, 0, :, i])
                   for i, name in enumerate(future_names)})
    groups.update({name: group_value(raw['hist_exog'][0, 0, 0, 0, :, i])
                   for i, name in enumerate(historical_names)})
    return float(raw['baseline_predictions'][0, 0, 0, 0]), groups


def select_dates(df_test, horizon, step, mode, date=None):
    import numpy as np
    import pandas as pd
    starts = df_test['ds'].iloc[::step]
    starts = starts[starts + pd.Timedelta(hours=horizon - 1) <= df_test['ds'].max()]
    special = list(pd.to_datetime(['2025-04-30', '2025-05-01', '2025-05-05', '2025-05-09', '2025-05-10']))
    if mode == 'pilot':
        selected = [(pd.Timestamp(date or '2025-05-09 00:00'), 'pilot')]
    else:
        regular = starts[~starts.isin(special)]
        selected = []
        for _, group in regular.groupby(regular.dt.to_period('M')):
            for i in np.linspace(0, len(group) - 1, 5, dtype=int):
                selected.append((group.iloc[i], 'regular'))
        selected += [(d, 'targeted') for d in special]
        if len(selected) != 30 or len(set(d for d, _ in selected)) != 30:
            raise ValueError('Ожидается 30 уникальных окон.')
    if not set(d for d, _ in selected).issubset(set(starts)):
        raise ValueError('Дата должна быть началом полного окна на сетке 3 ч.')
    return sorted(selected)


def process_result(pred, explanations, normal, date, times, lead,
                   futr, hist, input_size, horizon, out, seconds):
    import numpy as np
    import pandas as pd
    explanation = explanations['NBEATSx']
    tag = f'{date:%Y%m%d_%H%M}_lead{lead:02d}'
    raw = {key: as_array(explanation[key]) for key in
           ('insample', 'futr_exog', 'hist_exog', 'baseline_predictions')}
    # Сохраняем до проверок. Массивы содержат повторённые групповые вклады.
    np.savez_compressed(out / f'{tag}.npz', **raw)
    pred = pred.sort_values('ds')
    if not pd.DatetimeIndex(pred['ds']).equals(times):
        raise ValueError('Даты explain() не совпадают.')
    if not np.allclose(pred['NBEATSx'], normal['NBEATSx'], atol=0.05, rtol=0):
        raise RuntimeError('Прогноз explain() отличается от обычного predict().')
    base, groups = aggregate(explanation, futr, hist, input_size, horizon)
    y_pred = float(pred['NBEATSx'].iloc[lead - 1])
    reconstructed = base + sum(groups.values())
    residual = y_pred - reconstructed
    row = {'origin': date - pd.Timedelta(hours=1), 'ds': times[lead - 1], 'lead': lead,
           'prediction': y_pred, 'base_value': base, 'reconstructed': reconstructed,
           'additivity_error': residual, 'seconds': seconds, **groups}
    if not np.isclose(reconstructed, y_pred, atol=0.05, rtol=0):
        pd.DataFrame([row]).to_csv(out / 'failed_additivity.csv', index=False)
        raise RuntimeError(f'Нарушена аддитивность: {residual:.6f} МВт·ч. Сырые данные сохранены.')
    return row


def save_summary(rows, out, names, leads):
    import pandas as pd
    from matplotlib.figure import Figure
    table = pd.DataFrame(rows)
    table.to_csv(out / 'shap_values.csv', index=False)
    subsets = [('all', table)]
    if (table['sample'] == 'regular').any():
        subsets.append(('regular', table[table['sample'] == 'regular']))
    periods = [('selected', leads)] if leads not in (list(range(1, 4)), list(range(1, 25))) else []
    for label, hours in [('1-3', list(range(1, 4))), ('1-24', list(range(1, 25)))]:
        if set(hours).issubset(leads):
            periods.append((label, hours))
    result, by_lead = [], []
    for subset, data in subsets:
        # Для графиков по заблаговременности используем одинаковые полные окна.
        counts = data.groupby('origin')['lead'].nunique()
        complete = data[data['origin'].isin(counts[counts == len(leads)].index)]
        if complete.empty:
            continue
        by = complete.groupby('lead')[names].agg(lambda col: col.abs().mean()).reset_index()
        by.insert(0, 'sample', subset)
        by.insert(2, 'windows', complete['origin'].nunique())
        by_lead.append(by)
        for label, hours in periods:
            sample = complete[complete['lead'].isin(hours)]
            importance = sample[names].abs().mean().sort_values(ascending=False)
            for feature, value in importance.items():
                result.append({'sample': subset, 'horizon': label, 'feature': feature,
                               'mean_abs_shap': value, 'windows': sample['origin'].nunique(), 'count': len(sample)})
            fig = Figure(figsize=(9, 6)); ax = fig.subplots()
            importance.sort_values().plot.barh(ax=ax)
            ax.set_xlabel('Средний абсолютный групповой вклад, МВт·ч')
            ax.set_title(f'N-BEATSx: {label}; выборка {subset}, окон {sample.origin.nunique()}')
            fig.tight_layout(); fig.savefig(out / f'mean_abs_shap_{label}_{subset}.png', dpi=180)
    pd.DataFrame(result).to_csv(out / 'shap_importance.csv', index=False)
    if by_lead:
        pd.concat(by_lead, ignore_index=True).to_csv(out / 'shap_by_lead.csv', index=False)


def waterfall(row, names, out):
    """Локальный график: последовательное сложение групповых вкладов."""
    from matplotlib.figure import Figure
    ordered = sorted(names, key=lambda name: abs(row[name]), reverse=True)
    base = row['base_value']; current = base
    fig = Figure(figsize=(10, 7)); ax = fig.subplots()
    for i, name in enumerate(ordered):
        value = row[name]; end = current + value
        ax.barh(i, abs(value), left=min(current, end), color='#b94a65' if value >= 0 else '#417baa')
        if i < len(ordered)-1:
            ax.plot([end, end], [i + .4, i + .6], color='gray', lw=.8)
        current = end
    ax.set_yticks(range(len(ordered)), [f'{n} ({row[n]:+.2f})' for n in ordered])
    ax.invert_yaxis()
    ax.axvline(base, color='gray', ls='--', label=f'База {base:.2f}')
    ax.axvline(row['prediction'], color='black', ls=':', label=f'Прогноз {row["prediction"]:.2f}')
    ax.set_xlim(min(base, row['prediction'], min(base + sum(row[n] for n in ordered[:i]) for i in range(len(ordered)+1))) - 10,
                max(base, row['prediction'], max(base + sum(row[n] for n in ordered[:i]) for i in range(len(ordered)+1))) + 10)
    ax.set_xlabel('Электропотребление, МВт·ч'); ax.legend(loc='best')
    ax.set_title(f'Групповые значения Шепли: {row["ds"]:%d.%m.%Y %H:%M}, lead={row["lead"]}')
    fig.tight_layout(); fig.savefig(out / f'waterfall_{row["ds"]:%Y%m%d_%H%M}_lead{row["lead"]:02d}.png', dpi=180)


def main(args):
    import yaml
    from run import configure_cpu
    config = yaml.safe_load((ROOT / 'configs/config.yaml').read_text(encoding='utf-8'))
    cpu_report = configure_cpu(config)

    import numpy as np
    import pandas as pd
    import torch
    import captum
    import neuralforecast
    from neuralforecast import NeuralForecast
    from src.data_loader import load_data
    from src.features import prepare_features
    from src.model import prepare_model_data, split_data

    if neuralforecast.__version__ != '3.1.4' or not hasattr(NeuralForecast, 'explain'):
        raise RuntimeError('Скрипт рассчитан на NeuralForecast 3.1.4. Проверь версию; не обновляй её автоматически.')
    print(f'NeuralForecast: {neuralforecast.__version__}; Captum: {captum.__version__}')
    futr = config['future_exogenous_features']
    hist = config['historical_exogenous_features']
    input_size = config['model']['input_size']
    horizon = config['model']['horizon']
    step = config['forecast']['step']
    if (input_size, horizon, step, len(futr), len(hist)) != (168, 24, 3, 11, 1):
        raise ValueError('Требуется полная конфигурация N-BEATSx: 168/24/3, 11 будущих и 1 исторический признак.')
    leads = sorted(set(args.leads or ([24] if args.mode == 'pilot' else list(range(1, 25)))))
    if args.mode == 'full' and (args.date or args.leads):
        raise ValueError('Для full используются все 30 окон и 24 часа; --date/--leads только для pilot.')
    if not leads or min(leads) < 1 or max(leads) > horizon:
        raise ValueError('Заблаговременность задаётся целыми числами от 1 до 24.')

    out = ROOT / config['paths']['results_dir'] / ('run_shap_grouped_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    (out / 'cpu_resources.txt').write_text(cpu_report + '\n', encoding='utf-8')
    (out / 'config_used.yaml').write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
    print(f'Результаты: {out}', flush=True)
    df = prepare_features(load_data(ROOT / config['paths']['data_file']))
    df_nf, exog = prepare_model_data(df, config)
    train, valid, test = split_data(df_nf, exog, config)
    if (len(train), len(valid), len(test)) != (78887, 8784, 3624):
        raise ValueError('Изменились размеры согласованных выборок. Проверь данные и конфигурацию.')
    selected = select_dates(test, horizon, step, args.mode, args.date)
    pd.DataFrame(selected, columns=['forecast_start', 'sample']).to_csv(out / 'explained_windows.csv', index=False)
    print(f'Окон: {len(selected)}, заблаговременности: {leads}', flush=True)
    start_time = time.perf_counter()
    # Используем только ранее сохранённую собственную модель; fit здесь отсутствует.
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    saved = yaml.safe_load((checkpoint.parent / 'config_used.yaml').read_text(encoding='utf-8'))
    for key in ('model', 'split', 'future_exogenous_features', 'historical_exogenous_features'):
        if saved[key] != config[key]:
            raise ValueError(f'Конфигурация сохранённой модели отличается: {key}')
    nf = NeuralForecast.load(path=str(checkpoint))
    print(f'Загружена модель: {checkpoint}. Повторного обучения нет.', flush=True)
    model = nf.models[0]
    if (len(nf.models) != 1 or type(model).__name__ != 'NBEATSx' or model.h != horizon
            or model.input_size != input_size or list(model.futr_exog_list) != futr
            or list(model.hist_exog_list) != hist or model.stat_exog_list):
        raise ValueError('Загруженная модель не соответствует полной конфигурации.')
    load_seconds = time.perf_counter() - start_time
    (out / 'method.txt').write_text(
        f'NeuralForecast: {neuralforecast.__version__}\nCaptum: {captum.__version__}\nPyTorch: {torch.__version__}\n'
        'Метод: групповой ShapleyValueSampling (Captum), через explain() и временную подстановку feature_mask.\n'
        'Базовое состояние: нулевые входные тензоры штатного объяснителя; не средний прогноз.\n'
        '13 групп, 25 перестановок, seed=1, perturbations_per_eval=1.\n'
        'История нагрузки и маска образуют одну группу, отдельные вклады y и маски не определяются.\n'
        'Каждая траектория экзогенного признака образует одну группу.\n'
        'Групповой вклад учитывается один раз, а не суммируется по отсчётам.\n'
        f'Модель: {checkpoint}\nПовторного обучения нет. Загрузка: {load_seconds:.2f} с.\n'
        f'Режим: {args.mode}; заблаговременности: {leads}; запланировано окон: {len(selected)}\n'
        'Выборка full: 5 систематически распределённых окон каждого месяца и 5 целевых майских/предмайских окон.\n'
        'Рейтинги: среднее абсолютное значение группового вклада; отдельно вся выборка и 25 систематических окон.\n'
        'Выборка ограничена, не случайная; маскирование может создавать нетипичные сочетания.\n'
        'Сырые массивы npz содержат повторённые групповые значения, не индивидуальные SHAP.\n', encoding='utf-8')
    names = ['Load_history'] + futr + hist
    rows = []
    analysis_start = time.perf_counter()
    for window_number, (date, sample) in enumerate(selected, 1):
        # Та же история, что в forecasting.py; факты будущих 24 часов не передаются.
        history = df_nf.loc[df_nf['ds'] < date, ['ds', 'y', 'unique_id'] + exog].copy()
        times = pd.date_range(date, periods=horizon, freq='h')
        future = df_nf.loc[df_nf['ds'].isin(times), ['ds', 'unique_id'] + futr].copy()
        if not pd.DatetimeIndex(future['ds']).equals(times) or history['ds'].iloc[-1] != date - pd.Timedelta(hours=1):
            raise ValueError('Нарушены границы прогнозного окна.')
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message=r'`isinstance\(treespec, LeafSpec\)` is deprecated.*',
                                    module=r'pytorch_lightning\.utilities\._pytree$')
            normal = nf.predict(df=history, futr_df=future).sort_values('ds')
        if not pd.DatetimeIndex(normal['ds']).equals(times):
            raise ValueError('Даты обычного прогноза не совпадают.')
        # По одному выходу за вызов: видимый прогресс и сохранение каждого часа.
        for lead in leads:
            print(f'Окно {window_number}/{len(selected)}: {date}, lead={lead}: групповой расчёт...', flush=True)
            tick = time.perf_counter()
            torch.manual_seed(1)
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message=r'`isinstance\(treespec, LeafSpec\)` is deprecated.*',
                                        module=r'pytorch_lightning\.utilities\._pytree$')
                pred, explanations = grouped_explain(nf, history, future, lead, input_size, horizon, len(futr), len(hist))
            row = process_result(pred, explanations, normal, date, times, lead,
                                 futr, hist, input_size, horizon, out,
                                 time.perf_counter() - tick)
            row['sample'] = sample
            row['y_actual'] = float(df_nf.loc[df_nf['ds'] == row['ds'], 'y'].iloc[0])
            row['error'] = row['y_actual'] - row['prediction']
            rows.append(row)
            pd.DataFrame(rows).to_csv(out / 'shap_values.csv', index=False)
            print(f"Проверка пройдена. Ошибка аддитивности: {row['additivity_error']:.6f}; время: {row['seconds']:.2f} с", flush=True)
        save_summary(rows, out, names, leads)
        for row in rows[-len(leads):]:
            if (args.mode == 'pilot' and row['lead'] in (leads[0], leads[-1])) or (
                    (date == pd.Timestamp('2025-01-01') and row['lead'] == 1) or
                    (date == pd.Timestamp('2025-05-09') and row['lead'] == 24)):
                waterfall(row, names, out)
    with (out / 'method.txt').open('a', encoding='utf-8') as file:
        file.write(f'Рассчитано пар окно–заблаговременность: {len(rows)}\nВремя анализа: {time.perf_counter()-analysis_start:.2f} с\n')
    print(f'Анализ завершён. Результаты: {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['pilot', 'full'], default='pilot', help='pilot: одно окно и один час; full: выбранные окна и 24 часа')
    parser.add_argument('--checkpoint', required=True, help='Путь к ранее сохранённой собственной модели')
    parser.add_argument('--date', help='Начало одного прогнозного окна, например 2025-05-09 00:00')
    parser.add_argument('--leads', type=int, nargs='+', help='Номера исследуемых часов (1–24)')
    main(parser.parse_args())
