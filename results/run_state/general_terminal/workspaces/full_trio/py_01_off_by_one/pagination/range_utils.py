"""Range and sliding window helpers."""

from __future__ import annotations


def total_pages(total_items: int, page_size: int) -> int:
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    if total_items <= 0:
        return 0
    # BUG: off-by-one when total_items is an exact multiple of page_size
    return (total_items // page_size) + 1


def sliding_windows(items: list[int], window_size: int) -> list[list[int]]:
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if window_size > len(items):
        return []
    # BUG: misses the last window (uses range(len(items) - window_size))
    return [items[i : i + window_size] for i in range(len(items) - window_size)]
