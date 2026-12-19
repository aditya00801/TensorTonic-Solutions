def decision_tree_split(X: list, y: list) -> list:
    n = len(y)
    m = len(X[0])

    # map labels to 0..C-1
    label_id = {}
    yi = []
    for lab in y:
        if lab not in label_id:
            label_id[lab] = len(label_id)
        yi.append(label_id[lab])
    C = len(label_id)

    total = [0] * C
    for c in yi:
        total[c] += 1
    total_sq = sum(c * c for c in total)

    best_num = best_den = None
    best = None

    for f in range(m):
        order = sorted(range(n), key=lambda i: X[i][f])
        left = [0] * C
        right = total[:]
        sL = 0              # sum of squared class counts, left
        sR = total_sq       # sum of squared class counts, right

        for pos in range(n - 1):
            i = order[pos]
            c = yi[i]
            sL += 2 * left[c] + 1
            left[c] += 1
            sR -= 2 * right[c] - 1
            right[c] -= 1

            v, nxt = X[i][f], X[order[pos + 1]][f]
            if v == nxt:
                continue    # not a boundary between unique values

            nL = pos + 1
            nR = n - nL
            # weighted Gini * n = (nL - sL/nL) + (nR - sR/nR)
            # = ((nL^2 - sL)*nR + (nR^2 - sR)*nL) / (nL*nR)   (exact integers)
            num = (nL * nL - sL) * nR + (nR * nR - sR) * nL
            den = nL * nR

            # strictly lower cost wins; features and thresholds are visited in
            # ascending order, so ties automatically keep the smallest ones
            if best is None or num * best_den < best_num * den:
                best_num, best_den = num, den
                best = [f, (v + nxt) / 2]

    return best