import ast
import csv
import gzip
import heapq
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def read_rows(path, record_keys):
    csv.field_size_limit(2**30)
    with gzip.open(path, 'rt', encoding='utf-8-sig') as file:
        first = next((line for line in file if line.strip()), '')
        if not first:
            raise ValueError(f'Пустой файл: {path}')
        if not first.lstrip().startswith(('{', '[')):
            yield from csv.DictReader(file, fieldnames=next(csv.reader([first])))
            return
        try:
            row = json.loads(first)
        except json.JSONDecodeError:
            row = json.loads(first + file.read())
            yield from expand_rows(row, record_keys)
            return
        yield from expand_rows(row, record_keys)
        for line in file:
            if line.strip():
                yield from expand_rows(json.loads(line), record_keys)


def expand_rows(row, record_keys):
    if isinstance(row, list):
        yield from row
    elif any(key in row for key in record_keys):
        yield row
    else:
        for key, value in row.items():
            if isinstance(value, dict):
                yield {'id': key, **value}


def parse_ratings(value):
    if isinstance(value, dict):
        return value
    if not value:
        return {}
    try:
        return json.loads(value.replace("'", '"'))
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def read_ratings(values):
    ratings = []
    for item, value in values.items():
        timestamp = None
        if isinstance(value, dict):
            timestamp = value.get('timestamp', value.get('ts', value.get('time')))
            value = value.get('rating', value.get('value'))
        if value in (0, 1, '0', '1'):
            ratings.append((str(item), int(value), timestamp))
    return ratings


def load_ratings(folder, seed, max_users, min_history):
    rng = np.random.default_rng(seed)
    users = []
    all_items = set()
    rows_seen = 0
    eligible = 0
    n_train = 0
    n_test = 0
    path = Path(folder) / 'user_ratings.gz'
    for row in read_rows(path, ('trainRatings', 'testRatings')):
        train = parse_ratings(row.get('trainRatings'))
        test = parse_ratings(row.get('testRatings'))
        all_items.update(map(str, train))
        all_items.update(map(str, test))
        rows_seen += 1
        n_train += len(train)
        n_test += len(test)
        if len(train) < min_history or (1 not in train.values() and '1' not in train.values()
                                         and not any(isinstance(v, dict) for v in train.values())):
            continue
        eligible += 1
        priority = float(rng.random())
        if len(users) < max_users or priority > users[0][0]:
            entry = (priority, rows_seen, read_ratings(train), read_ratings(test))
            if len(users) < max_users:
                heapq.heappush(users, entry)
            else:
                heapq.heapreplace(users, entry)

    sample = [(uid, train, test) for _, uid, train, test in sorted(users, key=lambda x: x[1])]
    sampled_items = {item for _, train, test in sample for item, _, _ in train + test}
    summary = pd.DataFrame([
        ('Исходные данные', rows_seen, len(all_items), n_train, n_test),
        ('Подвыборка (оценки 0 и 1)', len(sample), len(sampled_items),
         sum(len(train) for _, train, _ in sample), sum(len(test) for _, _, test in sample))
    ], columns=['Этап', 'Пользователи', 'Объекты', 'Train', 'Test'])
    return sample, summary, eligible


def split_users(sample, seed):
    rng = np.random.default_rng(seed)
    history, fit, valid, test = {}, {}, {}, {}
    temporal = 0
    for uid, train_rows, test_rows in sample:
        # При равных метках порядок фиксируется по ID объекта.
        times = pd.to_datetime(pd.Series([time for _, _, time in train_rows]),
                               format='mixed', utc=True, errors='coerce')
        if times.notna().all():
            order = np.lexsort(([i for i, _, _ in train_rows], times.astype('int64')))
            ordered = [train_rows[i] for i in order]
            temporal += 1
        else:
            ordered = [train_rows[i] for i in rng.permutation(len(train_rows))]
        n = len(ordered)
        first = max(1, int(n * 0.6))
        second = min(n - 1, max(first + 1, int(n * 0.8)))
        history[uid] = {i: y for i, y, _ in ordered[:first]}
        fit[uid] = {i: y for i, y, _ in ordered[first:second]}
        valid[uid] = {i: y for i, y, _ in ordered[second:]}
        test[uid] = {i: y for i, y, _ in test_rows}
    return history, fit, valid, test, temporal


def get_catalog(history, limit):
    frequency = Counter(item for ratings in history.values() for item, y in ratings.items())
    items = sorted(frequency, key=lambda item: (-frequency[item], item))[:limit]
    return items


def load_meta(folder, items):
    wanted = set(items)
    docs = {}
    path = Path(folder) / 'item_meta.gz'
    id_keys = ('id', 'itemId', 'item_id', 'objectId', 'itemID', 'item', 'itemid')
    fields = ('title', 'name', 'description', 'text', 'snippet', 'body', 'content', 'tags', 'category')
    for row in read_rows(path, id_keys + fields):
        item = next((str(row[k]) for k in id_keys if k in row), None)
        if item in wanted:
            docs[item] = ' '.join(str(row[k]) for k in fields if row.get(k))
    return [docs.get(item, '') for item in items]


def encode(rows, ids):
    return {uid: {ids[item]: y for item, y in ratings.items() if item in ids}
            for uid, ratings in rows.items()}

