import math

def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    """
    Returns a predicted class label for every test sample.
    """
    n = len(X_train)
    groups = {}
    for row, label in zip(X_train, y_train):
        groups.setdefault(label, []).append(row)

    model = []
    for label in sorted(groups):
        rows = groups[label]
        n_c = len(rows)
        stats = []
        for column in zip(*rows):
            mean = sum(column) / n_c
            var = sum((x - mean) ** 2 for x in column) / n_c + 1e-9
            stats.append((mean, var, -0.5 * math.log(2 * math.pi * var)))
        model.append((label, math.log(n_c / n), stats))

    predictions = []
    for sample in X_test:
        scores = []
        for label, log_prior, stats in model:
            score = log_prior
            for x, (mean, var, log_term) in zip(sample, stats):
                score += log_term - (x - mean) ** 2 / (2 * var)
            scores.append((score, label))
        predictions.append(max(scores, key=lambda s: s[0])[1])

    return predictions