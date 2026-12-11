import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from torch.nn import functional as F


def lightgcn(history, n_items, seed, dim=48, epochs=28):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    users = list(history)
    rows, cols = [], []
    for row, uid in enumerate(users):
        for item, y in history[uid].items():
            if y == 1:
                rows.append(row)
                cols.append(item)
    n_users = len(users)
    n_nodes = n_users + n_items
    rows = np.array(rows, dtype=np.int64)
    cols = np.array(cols, dtype=np.int64)
    if not len(rows):
        raise ValueError('В доступной истории нет положительных оценок.')

    adjacency = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, cols + n_users)), shape=(n_nodes, n_nodes)
    )
    adjacency = (adjacency + adjacency.T).tocoo()
    degrees = np.asarray(adjacency.sum(axis=1)).ravel().clip(1)
    weights = 1 / np.sqrt(degrees[adjacency.row] * degrees[adjacency.col])
    graph = torch.sparse_coo_tensor(
        np.stack([adjacency.row, adjacency.col]), weights.astype('float32'),
        size=adjacency.shape
    ).coalesce()
    embedding = torch.nn.Parameter(torch.randn(n_nodes, dim) * 0.1)
    optimizer = torch.optim.Adam([embedding], lr=0.025)
    rng = np.random.default_rng(seed)

    def propagate():
        layer1 = torch.sparse.mm(graph, embedding)
        layer2 = torch.sparse.mm(graph, layer1)
        return (embedding + layer1 + layer2) / 3

    positives = [set(item for item, y in history[u].items() if y == 1) for u in users]
    trainable = np.flatnonzero([len(positives[u]) < n_items for u in rows])
    if not len(trainable):
        raise ValueError('Для BPR нужен хотя бы один неоценённый объект.')

    losses = []
    for _ in range(epochs):
        epoch_loss = []
        for batch in np.array_split(rng.permutation(trainable), min(4, max(1, len(trainable) // 16384))):
            u, p = rows[batch], cols[batch]
            negatives = rng.integers(n_items, size=len(batch))
            for j, user in enumerate(u):
                while negatives[j] in positives[user]:
                    negatives[j] = rng.integers(n_items)
            vectors = propagate()
            positive_score = (vectors[u] * vectors[n_users + p]).sum(dim=1)
            negative_score = (vectors[u] * vectors[n_users + negatives]).sum(dim=1)
            regularization = sum(embedding[index].square().sum(dim=1).mean()
                                 for index in (u, n_users + p, n_users + negatives))
            loss = F.softplus(negative_score - positive_score).mean() + 0.001 * regularization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss.append(loss.item())
        losses.append(np.mean(epoch_loss))

    interactions = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                                     shape=(n_users, n_items))
    with torch.no_grad():
        vectors = normalize(propagate()[n_users:].numpy())
    return vectors, interactions, losses


def text_vectors(docs, seed):
    if not any(docs):
        raise ValueError('Не найдены тексты для каталога. Проверьте поля и ID в item_meta.gz.')
    docs = [doc[:1500] for doc in docs]
    words = TfidfVectorizer(ngram_range=(1, 2), max_features=40000,
                           dtype=np.float32).fit_transform(docs)
    chars = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), max_features=30000,
                           dtype=np.float32).fit_transform(docs)
    svd = TruncatedSVD(n_components=min(64, chars.shape[1] - 1), random_state=seed)
    semantic = normalize(svd.fit_transform(chars))
    return words, chars, semantic


def make_pairs(vectors, interactions, words, chars, semantic, list_size):
    # Объединяем кандидатов из графа, совместных оценок и текстового поиска.
    cooc = normalize(interactions.T.tocsr()).astype('float32')
    popularity = np.asarray(interactions.sum(axis=0)).ravel()
    frames = []
    n_items = len(vectors)
    list_size = min(n_items - 1, list_size)
    if list_size < 1:
        raise ValueError('В каталоге должно быть минимум два объекта.')

    for start in range(0, n_items, 128):
        sources = np.arange(start, min(start + 128, n_items))
        graph_sim = vectors[sources] @ vectors.T
        cooc_sim = (cooc[sources] @ cooc.T).toarray()
        text_sim = semantic[sources] @ semantic.T

        selected = []
        for row, source in enumerate(sources):
            scores = [0.6 * graph_sim[row] + 0.4 * cooc_sim[row], text_sim[row].copy()]
            candidate_lists = []
            for score in scores:
                score[source] = -np.inf
                candidate_lists.append(np.argsort(-score, kind='stable')[:list_size])
            candidates = np.unique(np.concatenate(candidate_lists))
            selected.append(pd.DataFrame({
                'source': source, 'item': candidates,
                'graph': graph_sim[row, candidates], 'cooc': cooc_sim[row, candidates],
                'text': text_sim[row, candidates], 'popularity': popularity[candidates],
            }))
        block = pd.concat(selected, ignore_index=True)
        left, right = block.source.to_numpy(), block.item.to_numpy()
        block['words'] = np.asarray(words[left].multiply(words[right]).sum(axis=1)).ravel()
        block['chars'] = np.asarray(chars[left].multiply(chars[right]).sum(axis=1)).ravel()
        frames.append(block)
    return pd.concat(frames, ignore_index=True)
