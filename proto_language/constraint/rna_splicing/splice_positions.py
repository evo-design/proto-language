"""Shared donor/acceptor position handling for the splice-site constraints.

The SpliceTransformer and SpliceAI/SpliceAI2/Pangolin constraints all take
zero-indexed site positions into the concatenated target and score each site as
the peak probability within ``+/- peak_search_radius`` rows. These helpers own
the position-list coercion and the peak-window rule, so forward and backward
scoring index the same rows. Negative positions count back from the end of the
scored target, Python-style (``-1`` is its last base); positions outside the
target raise.

Examples:
    >>> as_position_list(42)  # [42]
    >>> peak_windows([5, -1], radius=1, length=10)  # [[4, 5, 6], [8, 9]]
"""


def as_position_list(value: int | list[int]) -> list[int]:
    """Wrap a single position in a list; pass lists through unchanged.

    Used as a ``mode="before"`` field validator so configs accept ``donor_pos=50``
    as well as ``donor_pos=[50, 120]``.

    Args:
        value (int | list[int]): One position or a list of positions.

    Returns:
        list[int]: ``[value]`` for an integer, otherwise ``value`` itself.
    """
    if isinstance(value, int):
        return [value]
    return value


def peak_windows(positions: list[int], radius: int, length: int) -> list[list[int]]:
    """Return the target rows searched for each site's peak probability.

    Each window covers ``position +/- radius`` clipped to ``[0, length)``, so it is
    never empty. A negative position is first resolved against ``length``
    (``-1`` is the last row).

    Args:
        positions (list[int]): Zero-indexed site positions in the scored target;
            negative values count from its end.
        radius (int): Rows searched on each side of the site; ``0`` scores the site only.
        length (int): Length of the scored target (rows of the prediction track).

    Returns:
        list[list[int]]: One ascending list of row indices per position, in input order.

    Raises:
        ValueError: If a position falls outside a target of ``length`` rows.
    """
    windows = []
    for pos in positions:
        row = pos + length if pos < 0 else pos
        if not 0 <= row < length:
            raise ValueError(f"Splice position {pos} is outside the target of length {length}.")
        windows.append(list(range(max(0, row - radius), min(length, row + radius + 1))))
    return windows
