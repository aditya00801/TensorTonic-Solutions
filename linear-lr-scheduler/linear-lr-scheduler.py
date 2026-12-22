def linear_lr(step: int, total_steps: int, initial_lr: float, final_lr: float = 0.0, warmup_steps: int = 0) -> float:
    """
    Returns the learning rate as a float
    """
    # Special case: no training steps
    if total_steps == 0:
        return float(final_lr)

    # Training is over
    if step >= total_steps:
        return float(final_lr)

    # Warmup: rise from 0 to initial_lr
    if step < warmup_steps:
        return float(initial_lr * step / warmup_steps)

    # Decay: go from initial_lr to final_lr
    fraction = (step - warmup_steps) / (total_steps - warmup_steps)
    return float(initial_lr + fraction * (final_lr - initial_lr))