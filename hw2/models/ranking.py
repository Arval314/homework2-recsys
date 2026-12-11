import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


REL_FEATURES = ['graph', 'cooc', 'chars', 'popularity']
ATTR_FEATURES = ['graph', 'cooc', 'chars', 'words', 'text', 'popularity', 'relevance']
USER_FEATURES = ['attractiveness', 'attr_mean', 'relevance', 'cooc', 'popularity', 'n_sources']


def fit_relevance(pairs, docs, seed):
    pairs = pairs.copy()
    has_text = np.array([bool(doc.strip()) for doc in docs])
    labelable = has_text[pairs.source] & has_text[pairs.item]
    # Слабая разметка. Словарный TF-IDF и LSA не входят в признаки классификатора.
    positive = (pairs.words >= 0.18) & (pairs.text >= 0.45)
    negative = (pairs.words <= 0.05) & (pairs.text <= 0.20)
    labeled = labelable & (positive | negative)
    pairs['label'] = np.where(labeled, positive.astype(int), np.nan)

    # Для оценки удерживаем обе ориентации пары в одном разбиении.
    left = np.minimum(pairs.source, pairs.item).to_numpy(dtype=np.uint64)
    right = np.maximum(pairs.source, pairs.item).to_numpy(dtype=np.uint64)
    holdout = (left * 2654435761 + right * 97531) % 5 == 0
    train = pairs[labeled & ~holdout]
    if train.label.nunique() != 2:
        raise ValueError('В разметке релевантности должно быть два класса.')
    model = LogisticRegression(class_weight='balanced', max_iter=500, random_state=seed)
    model.fit(train[REL_FEATURES], train.label)
    pairs['relevance'] = model.predict_proba(pairs[REL_FEATURES])[:, 1]
    return pairs, pairs[labeled & holdout]


def group_lists(pairs, order):
    sorted_pairs = pairs.sort_values([order, 'item'], ascending=[False, True])
    return dict(tuple(sorted_pairs.groupby('source', sort=False)))


def pair_examples(lists, history, ratings):
    lookup = {source: dict(zip(rows.item, rows.index)) for source, rows in lists.items()}
    indices, users, labels = [], [], []
    for uid, seen in history.items():
        unseen_ratings = ratings[uid].keys() - seen.keys()
        for source, y in seen.items():
            if y == 1 and source in lookup:
                neighbors = lookup[source]
                for item in unseen_ratings & neighbors.keys():
                    indices.append(neighbors[item])
                    users.append(uid)
                    labels.append(ratings[uid][item])
    if not indices:
        return pd.DataFrame()
    pairs = pd.concat(lists.values()).loc[indices].copy()
    pairs['user'] = users
    pairs['rating'] = labels
    return pairs.reset_index(drop=True)


def fit_boosted(features, labels, seed, leaves=15):
    if pd.Series(labels).nunique() != 2:
        raise ValueError('Для обучения нужны оценки 0 и 1.')
    model = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.08,
                                           max_leaf_nodes=leaves, min_samples_leaf=15,
                                           l2_regularization=1, random_state=seed)
    return model.fit(features, labels)


def user_candidates(lists, seen):
    frames = [lists[source] for source, y in seen.items() if y == 1 and source in lists]
    if not frames:
        return pd.DataFrame(columns=['item', *USER_FEATURES, 'raw_score'])
    pool = pd.concat(frames, ignore_index=True)
    pool = pool[~pool.item.isin(seen)]
    return pool.groupby('item', as_index=False).agg(
        raw_score=('raw_score', 'max'),
        relevance=('relevance', 'max'),
        attractiveness=('attractiveness', 'max'),
        attr_mean=('attractiveness', 'mean'),
        cooc=('cooc', 'max'),
        popularity=('popularity', 'max'),
        n_sources=('source', 'size'),
    )


def recommend(frame, score, limit):
    return frame.sort_values([score, 'item'], ascending=[False, True]).item.head(limit).tolist()


def top_metrics(ranked, relevant, k=10):
    hits = np.isin(ranked[:k], list(relevant))
    discounts = 1 / np.log2(np.arange(2, k + 2))
    dcg = (hits * discounts[:len(hits)]).sum()
    ideal = discounts[:min(k, len(relevant))].sum()
    return dcg / ideal, hits.sum() / len(relevant)


def eligible_targets(history_raw, seen_raw, targets, ids):
    result = {}
    counts = dict(users_total=len(targets), users_no_anchor=0, users_no_target=0,
                  positive_total=0, outside_catalog=0, already_seen=0,
                  positive_without_anchor=0, positive_kept=0)
    for uid, ratings in targets.items():
        positives = {item for item, y in ratings.items() if y == 1}
        counts['positive_total'] += len(positives)
        already_seen = positives & seen_raw[uid].keys()
        counts['already_seen'] += len(already_seen)
        unseen = positives - already_seen
        allowed = {ids[item] for item in unseen if item in ids}
        counts['outside_catalog'] += len(unseen) - len(allowed)
        if not any(y == 1 and item in ids for item, y in history_raw[uid].items()):
            counts['users_no_anchor'] += 1
            counts['positive_without_anchor'] += len(allowed)
        elif not allowed:
            counts['users_no_target'] += 1
        else:
            result[uid] = allowed
            counts['positive_kept'] += len(allowed)
    return result, pd.Series(counts)

