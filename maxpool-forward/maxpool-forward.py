def maxpool_forward(X: list, pool_size: int, stride: int) -> list:
    """
    Returns the maximum value from every pooling window.
    """
    H, W = len(X), len(X[0])
    H_out = (H - pool_size) // stride + 1
    W_out = (W - pool_size) // stride + 1

    out = []
    for i in range(H_out):
        top = i * stride
        row_out = []
        for j in range(W_out):
            left = j * stride
            window_max = max(
                max(row[left:left + pool_size])
                for row in X[top:top + pool_size]
            )
            row_out.append(window_max)
        out.append(row_out)

    return out