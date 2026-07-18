import re
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)

WINDOWS = [1, 3, 7, 14, 30, 90]
EVENT_TYPES = ['item_view', 'search', 'favorite', 'chat_open', 'call_click']


def add_base_features(df):
    '''Добавляет признаки из времени назначения и готовых оконных агрегатов.'''
    data = df.copy()

    assignment_ts = pd.to_datetime(data['assignment_ts'])
    hour = assignment_ts.dt.hour + assignment_ts.dt.minute / 60
    weekday = assignment_ts.dt.weekday

    data['assignment_minute'] = assignment_ts.dt.minute
    data['assignment_hour_float'] = hour
    data['hour_sin'] = np.sin(2 * np.pi * hour / 24)
    data['hour_cos'] = np.cos(2 * np.pi * hour / 24)
    data['weekday_sin'] = np.sin(2 * np.pi * weekday / 7)
    data['weekday_cos'] = np.cos(2 * np.pi * weekday / 7)
    data['is_business_hours'] = ((hour >= 9) & (hour < 18)).astype('int8')
    data['is_evening'] = ((hour >= 18) & (hour < 23)).astype('int8')
    data['is_night'] = ((hour < 7) | (hour >= 23)).astype('int8')

    # Собираем группы признаков вида item_views_1d, item_views_3d и т д
    window_groups = {}
    pattern = re.compile(r'^(.*)_(1d|3d|7d|14d|30d|90d)$')

    for column in data.columns:
        match = pattern.match(column)
        if match is None:
            continue

        feature_name = match.group(1)
        window = int(match.group(2)[:-1])
        window_groups.setdefault(feature_name, {})[window] = column

    for feature_name, columns in window_groups.items():
        if not all(window in columns for window in WINDOWS):
            continue

        values = {
            window: pd.to_numeric(data[columns[window]], errors='coerce')
            for window in WINDOWS
        }

        for window in WINDOWS:
            data[f'{feature_name}_per_day_{window}d'] = values[window] / window

        # Эти признаки показывают, насколько свежая активность выше обычного уровня.
        data[f'{feature_name}_trend_1_7d'] = values[1] - values[7] / 7
        data[f'{feature_name}_trend_3_14d'] = values[3] / 3 - values[14] / 14
        data[f'{feature_name}_trend_7_30d'] = values[7] / 7 - values[30] / 30
        data[f'{feature_name}_trend_30_90d'] = values[30] / 30 - values[90] / 90

        data[f'{feature_name}_share_1_7d'] = (values[1] + 0.5) / (values[7] + 1)
        data[f'{feature_name}_share_3_14d'] = (values[3] + 0.5) / (values[14] + 1)
        data[f'{feature_name}_share_7_30d'] = (values[7] + 0.5) / (values[30] + 1)

    for window in WINDOWS:
        assigned = pd.to_numeric(
            data[f'leadgen_prev_assigned_{window}d'], errors='coerce'
        )
        answered = pd.to_numeric(
            data[f'leadgen_prev_answered_{window}d'], errors='coerce'
        )
        positive = pd.to_numeric(
            data[f'leadgen_prev_positive_{window}d'], errors='coerce'
        )

        data[f'leadgen_answer_rate_{window}d'] = (answered + 0.5) / (assigned + 1)
        data[f'leadgen_positive_rate_{window}d'] = (positive + 0.25) / (assigned + 1)
        data[f'leadgen_positive_per_answer_{window}d'] = (
            positive + 0.25
        ) / (answered + 1)

        views = pd.to_numeric(data[f'item_views_{window}d'], errors='coerce')
        favorites = pd.to_numeric(data[f'item_favorites_{window}d'], errors='coerce')
        details = pd.to_numeric(data[f'detail_expands_{window}d'], errors='coerce')
        contacts = pd.to_numeric(data[f'user_contacts_{window}d'], errors='coerce')
        chats = pd.to_numeric(data[f'chat_opens_{window}d'], errors='coerce')
        calls = pd.to_numeric(data[f'call_clicks_{window}d'], errors='coerce')
        active_days = pd.to_numeric(
            data[f'active_days_auto_{window}d'], errors='coerce'
        )

        data[f'engagement_{window}d'] = views + 2 * favorites + details
        data[f'contact_intent_{window}d'] = contacts + chats + calls
        data[f'contact_per_view_{window}d'] = (
            contacts + chats + calls + 0.25
        ) / (views + 1)
        data[f'favorite_per_view_{window}d'] = (
            favorites + 0.25
        ) / (views + 1)
        data[f'engagement_per_active_day_{window}d'] = (
            views + favorites + details + contacts + chats + calls
        ) / (active_days + 1)

    data['seller_capacity_response'] = (
        pd.to_numeric(data['seller_inventory_count'], errors='coerce')
        * pd.to_numeric(data['seller_response_rate_30d'], errors='coerce')
    )
    data['price_minus_mileage'] = (
        pd.to_numeric(data['item_price_log'], errors='coerce')
        - pd.to_numeric(data['mileage_km_log'], errors='coerce')
    )
    data['user_activity_per_age'] = pd.to_numeric(
        data['user_active_days_30d'], errors='coerce'
    ) / (
        np.log1p(
            pd.to_numeric(data['user_age_days'], errors='coerce').clip(lower=0)
        )
        + 1
    )

    return data


def prepare_events(assignments, events):
    '''Оставляет только события до назначения.'''
    assignment_info = assignments[
        ['lead_id', 'assignment_ts', 'item_price_log']
    ].copy()
    assignment_info['assignment_ts'] = pd.to_datetime(
        assignment_info['assignment_ts']
    )
    assignment_info = assignment_info.rename(
        columns={'item_price_log': 'assignment_price_log'}
    )

    event_history = events.merge(assignment_info, on='lead_id', how='inner')
    event_history['event_ts'] = pd.to_datetime(event_history['event_ts'])

    # события в момент назначения и после него не используем.
    event_history = event_history[
        event_history['event_ts'] < event_history['assignment_ts']
    ].copy()

    event_history['age_hours'] = (
        event_history['assignment_ts'] - event_history['event_ts']
    ).dt.total_seconds() / 3600
    event_history['age_days'] = event_history['age_hours'] / 24
    event_history['event_day'] = event_history['event_ts'].dt.floor('D')
    event_history['ctx_number'] = pd.to_numeric(
        event_history['ctx_seq'].astype(str).str.extract(r'(\d+)')[0],
        errors='coerce',
    )
    event_history['price_diff'] = (
        event_history['item_price_log'] - event_history['assignment_price_log']
    )
    event_history['abs_price_diff'] = event_history['price_diff'].abs()
    event_history['intent_level'] = event_history['event_type'].map(
        {
            'search': 0,
            'item_view': 1,
            'favorite': 2,
            'chat_open': 3,
            'call_click': 4,
        }
    )

    return event_history.sort_values(['lead_id', 'event_ts'])



def clean_value(value):
    return str(value).replace('.', '_')


def pivot_counts(events, column, prefix):
    if events.empty:
        return pd.DataFrame()

    result = pd.crosstab(events['lead_id'], events[column])
    new_columns = []
    for value in result.columns:
        value_name = str(value).replace('.', '_')
        new_columns.append(f'{prefix}_{value_name}_count')
    result.columns = new_columns
    return result


def pivot_recency(events, column, prefix):
    if events.empty:
        return pd.DataFrame()

    result = events.pivot_table(
        index='lead_id',
        columns=column,
        values='age_hours',
        aggfunc='min',
    )
    new_columns = []
    for value in result.columns:
        value_name = str(value).replace('.', '_')
        new_columns.append(f'{prefix}_{value_name}_recency_h')
    result.columns = new_columns
    return result


def build_event_features(assignments, event_history):
    '''Собирает частоты, давности, последовательности и ценовую историю.'''
    lead_index = pd.Index(assignments['lead_id'], name='lead_id')
    group = event_history.groupby('lead_id', sort=False)
    parts = []

    core = pd.DataFrame(index=lead_index)
    core['evt_count_total'] = group.size()
    core['evt_unique_types'] = group['event_type'].nunique()
    core['evt_unique_days'] = group['event_day'].nunique()
    core['evt_unique_ctx'] = group['ctx_seq'].nunique()
    core['evt_unique_slots'] = group['src_slot'].nunique()
    core['evt_recency_hours'] = group['age_hours'].min()
    core['evt_oldest_hours'] = group['age_hours'].max()
    core['evt_mean_age_hours'] = group['age_hours'].mean()
    core['evt_age_std_hours'] = group['age_hours'].std()
    core['evt_span_hours'] = core['evt_oldest_hours'] - core['evt_recency_hours']
    core['evt_per_active_day'] = core['evt_count_total'] / (
        core['evt_unique_days'] + 0.5
    )

    for column in ['src_slot', 'ctx_number', 'item_price_log', 'price_diff']:
        stats = group[column].agg(['mean', 'std', 'min', 'max', 'median'])
        stats.columns = [f'evt_{column}_{stat}' for stat in stats.columns]
        core = core.join(stats)

    first_event = group.first()
    last_event = group.last()
    core['evt_first_type'] = first_event['event_type']
    core['evt_last_type'] = last_event['event_type']
    core['evt_first_ctx'] = first_event['ctx_seq']
    core['evt_last_ctx'] = last_event['ctx_seq']
    core['evt_first_slot'] = first_event['src_slot']
    core['evt_last_slot'] = last_event['src_slot']
    core['evt_last_price_diff'] = last_event['price_diff']
    core['evt_price_change_first_last'] = (
        last_event['item_price_log'] - first_event['item_price_log']
    )

    core['evt_last3_sequence'] = group['event_type'].agg(
        lambda values: '>'.join(values.iloc[-3:].astype(str))
    )

    gaps = event_history.copy()
    gaps['gap_hours'] = group['event_ts'].diff().dt.total_seconds() / 3600
    gap_stats = gaps.groupby('lead_id')['gap_hours'].agg(
        ['mean', 'std', 'min', 'max', 'median']
    )
    gap_stats.columns = [f'evt_gap_hours_{stat}' for stat in gap_stats.columns]
    core = core.join(gap_stats)
    core['evt_burstiness'] = core['evt_gap_hours_std'] / (
        core['evt_gap_hours_mean'] + 1
    )

    window_hours = {
        '1h': 1,
        '3h': 3,
        '6h': 6,
        '12h': 12,
        '1d': 24,
        '3d': 72,
        '7d': 168,
        '14d': 336,
        '30d': 720,
    }

    for window_name, hours in window_hours.items():
        recent = event_history[event_history['age_hours'] <= hours]
        core[f'evt_count_{window_name}'] = recent.groupby('lead_id').size()

        for event_type in EVENT_TYPES:
            event_subset = recent[recent['event_type'] == event_type]
            core[f'evt_{event_type}_count_{window_name}'] = (
                event_subset.groupby('lead_id').size()
            )

    for event_type in EVENT_TYPES:
        event_subset = event_history[event_history['event_type'] == event_type]
        event_group = event_subset.groupby('lead_id')

        core[f'evt_{event_type}_count_total'] = event_group.size()
        core[f'evt_{event_type}_recency_hours'] = event_group['age_hours'].min()
        core[f'evt_{event_type}_mean_age_hours'] = event_group['age_hours'].mean()

    for decay_hours in [6, 24, 72, 168, 720]:
        decay_column = f'decay_{decay_hours}h'
        event_history[decay_column] = np.exp(
            -event_history['age_hours'] / decay_hours
        )
        core[f'evt_decay_sum_{decay_hours}h'] = event_history.groupby(
            'lead_id'
        )[decay_column].sum()

        for event_type in EVENT_TYPES:
            event_subset = event_history[event_history['event_type'] == event_type]
            core[f'evt_{event_type}_decay_{decay_hours}h'] = event_subset.groupby(
                'lead_id'
            )[decay_column].sum()

    for event_type in EVENT_TYPES:
        core[f'evt_{event_type}_share_total'] = (
            core[f'evt_{event_type}_count_total'] / (core['evt_count_total'] + 1)
        )

    core['evt_recent_share_1d'] = core['evt_count_1d'] / (
        core['evt_count_total'] + 1
    )
    core['evt_recent_share_3d'] = core['evt_count_3d'] / (
        core['evt_count_total'] + 1
    )
    core['evt_activity_trend_1_30d'] = (
        core['evt_count_1d'] - core['evt_count_30d'] / 30
    )
    parts.append(core)

    for column, prefix in [('ctx_seq', 'evt_ctx'), ('src_slot', 'evt_slot')]:
        parts.append(pivot_counts(event_history, column, prefix))
        parts.append(pivot_recency(event_history, column, prefix))

        for window_name, hours in [('1d', 24), ('3d', 72), ('7d', 168)]:
            recent = event_history[event_history['age_hours'] <= hours]
            parts.append(
                pivot_counts(recent, column, f'{prefix}_{window_name}')
            )

    # Последние действия часто важнее старой истории, поэтому сохраняем три шага
    for position in range(1, 4):
        recent_event = group.nth(-position)[
            ['event_type', 'ctx_seq', 'src_slot', 'item_price_log', 'age_hours']
        ].copy()
        recent_event.columns = [
            f'evt_seq{position}_{column}' for column in recent_event.columns
        ]
        parts.append(recent_event)

    extra_stats = group.agg(
        evt_abs_price_diff_mean=('abs_price_diff', 'mean'),
        evt_abs_price_diff_min=('abs_price_diff', 'min'),
        evt_abs_price_diff_max=('abs_price_diff', 'max'),
        evt_intent_mean=('intent_level', 'mean'),
        evt_intent_max=('intent_level', 'max'),
        evt_intent_last=('intent_level', 'last'),
    )
    parts.append(extra_stats)

    features = pd.concat(parts, axis=1).reindex(lead_index)

    count_columns = [
        column
        for column in features.columns
        if '_count' in column
        or column.startswith('evt_unique_')
        or column.startswith('evt_decay_sum_')
        or '_decay_' in column
    ]
    features[count_columns] = features[count_columns].fillna(0)
    features['evt_has_history'] = (features['evt_count_total'] > 0).astype('int8')

    return features.reset_index()


def encode_pair(train, other, columns):
    '''Кодирует категории по трейну и оставляет числовые пропуски как NaN.'''
    x_train = train[columns].copy()
    x_other = other[columns].copy()

    categorical_columns = [
        column
        for column in columns
        if x_train[column].dtype == 'object'
        or str(x_train[column].dtype).startswith('category')
    ]

    for column in categorical_columns:
        train_values = x_train[column].fillna('__MISSING__').astype(str)
        other_values = x_other[column].fillna('__MISSING__').astype(str)

        categories = pd.Index(train_values.unique())
        mapping = pd.Series(np.arange(len(categories)), index=categories)

        x_train[column] = train_values.map(mapping).astype('int32')
        x_other[column] = other_values.map(mapping).fillna(-1).astype('int32')

    x_train = x_train.replace([np.inf, -np.inf], np.nan)
    x_other = x_other.replace([np.inf, -np.inf], np.nan)

    return x_train, x_other


def build_feature_tables(train, test, events):
    '''Строит один общий набор признаков для LightGBM и XGBoost.'''
    target = train['target'].copy()

    assignments = pd.concat(
        [train.drop(columns='target'), test],
        ignore_index=True,
    )

    base_features = add_base_features(assignments)
    event_history = prepare_events(assignments, events)
    event_features = build_event_features(assignments, event_history)

    all_features = base_features.merge(
        event_features,
        on='lead_id',
        how='left',
    )

    train_size = len(train)
    train_features = all_features.iloc[:train_size].copy().reset_index(drop=True)
    test_features = all_features.iloc[train_size:].copy().reset_index(drop=True)
    train_features['target'] = target.to_numpy()

    audit = {
        'all_events': len(events),
        'used_pre_assignment_events': len(event_history),
        'unused_events': len(events) - len(event_history),
        'train_shape': train_features.shape,
        'test_shape': test_features.shape,
    }

    return train_features, test_features, audit
