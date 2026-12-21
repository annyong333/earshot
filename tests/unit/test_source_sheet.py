"""The staff finder in earshot/source_sheet.py, on drawn pictures of music."""
import numpy as np
import pytest

pytest.importorskip("PIL")      # Pillow; the check environment may not have it yet
from earshot.source_sheet import find_staves, find_systems, stack, youtube_id  # noqa: E402


def page(staff_tops, lines=5, space=8, width=1000, height=600):
    g = np.ones((height, width), np.float32)
    for top in staff_tops:
        for i in range(lines):
            g[top + i * space, 100:900] = 0.1
        for x in range(150, 880, 40):          # note heads sitting on the lines
            g[top + 6: top + 12, x:x + 7] = 0.0
    return g


def test_grand_staves_make_one_line_of_music_each():
    g = page([60, 120, 300, 360])               # two systems, each treble + bass
    assert [s.lines for s in find_staves(g)] == [5, 5, 5, 5]
    systems = find_systems(g)
    assert [s.staves for s in systems] == [2, 2]
    assert systems[0].box[1] <= systems[1].box[0]      # they don't overlap


def test_tab_has_six_lines():
    assert [s.lines for s in find_staves(page([100], lines=6))] == [6]


def test_no_music_no_staves():
    rng = np.random.default_rng(0)
    assert find_systems(rng.random((600, 1000)).astype(np.float32)) == []
    assert find_systems(np.ones((600, 1000), np.float32)) == []


def test_stacking_makes_page_sized_pictures():
    from PIL import Image
    lines = [Image.new("L", (1200, 300), 255) for _ in range(9)]
    pages = stack(lines)
    assert len(pages) > 1 and all(p.width == 1200 and p.height <= 1.4 * 1200 + 300 for p in pages)


def test_youtube_links():
    assert youtube_id("https://youtu.be/J_ZOYiRhXgI?si=x") == "J_ZOYiRhXgI"
    assert youtube_id("https://www.youtube.com/watch?v=7bpZjkjo3Tw") == "7bpZjkjo3Tw"
    assert youtube_id("https://example.com/sheet.pdf") is None
