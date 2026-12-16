"""1-indexed pagination module."""

from __future__ import annotations
from typing import Any
from pagination.range_utils import total_pages


def get_page(items: list[Any], page: int, page_size: int) -> dict[str, Any]:
    if page < 1:
        raise ValueError("page must be >= 1")
    pages = total_pages(len(items), page_size)
    # BUG: off-by-one start/end slicing (includes an extra item and shifts start)
    start = page * page_size
    end = start + page_size + 1
    slice_items = items[start:end] if page <= pages else []
    return {
        "page": page,
        "page_size": page_size,
        "total_items": len(items),
        "total_pages": pages,
        "has_next": page < pages,
        "has_prev": page > 1 and pages > 0,
        "items": slice_items,
    }
