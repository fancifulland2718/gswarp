"""Compare dense caller-side updates with the indexed Graphdeco equations."""

import unittest

import torch

from gswarp.training import update_densification_stats


class DensificationStatsTests(unittest.TestCase):
    def test_matches_indexing_over_multiple_views(self):
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            for n in (0, 29):
                with self.subTest(device=device, n=n):
                    radii = torch.arange(n, dtype=torch.int32, device=device) % 11
                    index = torch.arange(n, device=device)
                    screen = torch.linspace(-1, 1, n * 6, device=device).reshape(n, 6)[:, ::2]
                    screen[::7] = float("nan")
                    initial = torch.arange(n, device=device, dtype=torch.float32)
                    initial[::7] = -0.0
                    expected = (initial.clone(), initial[:, None].clone(), initial[:, None].clone())
                    # The caller may own a strided column of a larger buffer.
                    actual = tuple(t.repeat_interleave(2, dim=0)[::2] for t in expected)
                    for use_mask in (False, True):
                        r = radii.masked_fill((index % 7 == 0) | (index % 3 == 0), 0)
                        visible = (r > 0) & ((index % 2 == 0) if use_mask else True)
                        m, g, c = expected
                        m[visible] = torch.maximum(m[visible], r[visible])
                        g[visible] += torch.norm(screen[visible, :2], dim=-1, keepdim=True)
                        c[visible] += 1
                        update_densification_stats(r, screen, *actual, visible=visible if use_mask else None)
                        for got, want in zip(actual, expected):
                            torch.testing.assert_close(got, want)
                            self.assertTrue(torch.equal(torch.signbit(got), torch.signbit(want)))
