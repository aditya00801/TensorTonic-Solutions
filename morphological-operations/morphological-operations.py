def morphological_op(image: list, kernel: list, operation: str) -> list:
    """
    Returns the eroded or dilated binary image.
    """
    h, w = len(image), len(image[0])
    kh, kw = len(kernel), len(kernel[0])
    ph, pw = kh // 2, kw // 2
    full = (1 << w) - 1

    # Each row -> integer, bit j = image[r][j]
    rows = [sum(v << j for j, v in enumerate(r)) for r in image]

    # Offsets of kernel cells equal to 1, relative to the kernel center
    active = [(ki - ph, kj - pw)
              for ki in range(kh) for kj in range(kw)
              if kernel[ki][kj] == 1]

    # Column-shifted copy of every row, computed once per distinct dj.
    # Bit j of the shifted row = pixel (r, j + dj); out of bounds -> 0.
    shifted = {}
    for dj in {dj for _, dj in active}:
        if dj >= 0:
            shifted[dj] = [r >> dj for r in rows]
        else:
            shifted[dj] = [(r << -dj) & full for r in rows]

    erode = (operation == "erode")
    out = []
    for i in range(h):
        acc = full if erode else 0
        for di, dj in active:
            r = i + di
            v = shifted[dj][r] if 0 <= r < h else 0  # padded row = zeros
            if erode:
                acc &= v
                if not acc:
                    break
            else:
                acc |= v
                if acc == full:
                    break
        out.append([(acc >> j) & 1 for j in range(w)])
    return out