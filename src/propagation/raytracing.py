from __future__ import annotations

from typing import Iterator


def bresenham_line_3d(
    x0: int, y0: int, z0: int, x1: int, y1: int, z1: int
) -> Iterator[tuple[int, int, int]]:
    """
    Algorytm Bresenhama w 3D. Zwraca kolejne komórki (x, y, z) na odcinku
    od (x0, y0, z0) do (x1, y1, z1) włącznie, każdą dokładnie raz.
    """
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    dz = abs(z1 - z0)

    xs = 1 if x1 > x0 else -1
    ys = 1 if y1 > y0 else -1
    zs = 1 if z1 > z0 else -1

    x, y, z = x0, y0, z0
    yield (x, y, z)

    if dx >= dy and dx >= dz:
        p1 = 2 * dy - dx
        p2 = 2 * dz - dx
        while x != x1:
            x += xs
            if p1 >= 0:
                y += ys
                p1 -= 2 * dx
            if p2 >= 0:
                z += zs
                p2 -= 2 * dx
            p1 += 2 * dy
            p2 += 2 * dz
            yield (x, y, z)
    elif dy >= dx and dy >= dz:
        p1 = 2 * dx - dy
        p2 = 2 * dz - dy
        while y != y1:
            y += ys
            if p1 >= 0:
                x += xs
                p1 -= 2 * dy
            if p2 >= 0:
                z += zs
                p2 -= 2 * dy
            p1 += 2 * dx
            p2 += 2 * dz
            yield (x, y, z)
    else:
        p1 = 2 * dy - dz
        p2 = 2 * dx - dz
        while z != z1:
            z += zs
            if p1 >= 0:
                y += ys
                p1 -= 2 * dz
            if p2 >= 0:
                x += xs
                p2 -= 2 * dz
            p1 += 2 * dy
            p2 += 2 * dx
            yield (x, y, z)


def bresenham_line(x0: int, y0: int, x1: int, y1: int) -> Iterator[tuple[int, int]]:
    """Wersja 2D"""
    for x, y, _ in bresenham_line_3d(x0, y0, 0, x1, y1, 0):
        yield (x, y)