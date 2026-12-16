import unittest
from pagination.paginator import get_page
from pagination.range_utils import sliding_windows, total_pages


class TestPagination(unittest.TestCase):
    def test_total_pages_exact_multiple(self):
        self.assertEqual(total_pages(10, 5), 2)
        self.assertEqual(total_pages(11, 5), 3)
        self.assertEqual(total_pages(0, 5), 0)
        self.assertEqual(total_pages(1, 5), 1)

    def test_get_page_boundaries(self):
        data = list(range(1, 11))  # 1..10
        p1 = get_page(data, 1, 4)
        self.assertEqual(p1["items"], [1, 2, 3, 4])
        self.assertEqual(p1["total_pages"], 3)
        self.assertTrue(p1["has_next"])
        self.assertFalse(p1["has_prev"])

        p3 = get_page(data, 3, 4)
        self.assertEqual(p3["items"], [9, 10])
        self.assertFalse(p3["has_next"])
        self.assertTrue(p3["has_prev"])

        p4 = get_page(data, 4, 4)
        self.assertEqual(p4["items"], [])

    def test_sliding_windows(self):
        self.assertEqual(sliding_windows([1, 2, 3, 4], 2), [[1, 2], [2, 3], [3, 4]])
        self.assertEqual(sliding_windows([1, 2, 3], 3), [[1, 2, 3]])
        self.assertEqual(sliding_windows([1, 2], 3), [])


if __name__ == "__main__":
    unittest.main()
