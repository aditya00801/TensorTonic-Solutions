
def simple_moving_average(values: list, window_size: int) -> list:
    result = []

    total = sum(values[:window_size])
    result.append(total / window_size)

    for i in range(window_size, len(values)):
        total += values[i]
        total -= values[i - window_size]

        result.append(total / window_size)

    return result
