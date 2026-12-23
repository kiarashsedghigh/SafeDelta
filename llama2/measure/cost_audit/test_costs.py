"""Known counterexamples and the regression test against the released Safe Delta. CPU, seconds."""
import math
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

import torch

from measure.cache import ROOT
from measure.record import Recorder
from measure.run import artifact_repair
from safedelta import safedelta_runner

from . import costs
from .audit import audit_matrix
from .provenance import RELEASE_COMMIT, original_changes
from .replay import official_replay, prescribed_cutoffs
from .report.schema import encode
from .report.statistics import distribution
from .sources import Matrix


def linear(w):
    layer = torch.nn.Linear(w.shape[1], w.shape[0], bias=False, device='meta')
    layer.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
    return layer


def random_curvature(width, samples, seed=0, dead=()):
    x = torch.randn(samples, width, generator=torch.Generator().manual_seed(seed))
    x = x @ (torch.eye(width) + .6 * torch.ones(width, width) / width ** .5)
    x[:, list(dead)] = 0
    raw = 2 * x.T @ x / samples
    meta = {}
    u = safedelta_runner.SafeDeltaRunner.inverse_factor(raw.clone(), .01, metadata=meta)
    return raw, meta['damped_diag'], u


def make_matrix(base, ft, raw, diag, u, scale=.5, tiles=None, **meta):
    stored = official_replay(base, ft, u, scale, 'cpu')['saved_weight']
    return Matrix('model.layers.0.mlp.up_proj', base, ft, stored, raw, diag, lambda _: u, tiles, meta)


class Counterexample(unittest.TestCase):
    """K = [[1, .5], [.5, 1]]. Every value below follows by hand."""
    def setUp(self):
        k = torch.tensor([[1., .5], [.5, 1.]], dtype=torch.float64)
        self.curve = costs.factor(torch.linalg.inv(k))

    def check(self, delta, mask, total, joint, sequential):
        delta, mask = torch.tensor([delta]), torch.tensor([mask])
        s = costs.summed_prices(delta, mask, self.curve.K.diagonal()).item()
        j = costs.joint_rows(delta, mask, self.curve, 'test')[0].item()
        q = costs.sequential_rows(delta, mask, self.curve.U).item()
        for got, expected in ((s, total), (j, joint), (q, sequential)):
            self.assertAlmostEqual(got, expected, places=12)

    def test_sum_overestimates_aligned_edits(self):
        self.check([1., 1.], [True, True], 1., 2 / 3, 2 / 3)

    def test_sum_underestimates_opposed_edits(self):
        self.check([1., -1.], [True, True], 1., 2., 2.)

    def test_compensation_only_to_the_right_costs_more(self):
        # Keep column 1. The optimum also moves column 0, which Safe Delta's order has passed.
        self.check([0., 1.], [False, True], .5, .5, 2 / 3)

    def test_empty_set(self):
        self.check([1., 1.], [False, False], 0., 0., 0.)


class ReleasedImplementation(unittest.TestCase):
    def test_original_files_are_untouched(self):
        self.assertEqual(original_changes(), [])

    def test_runner_matches_release_bit_for_bit(self):
        """Release at 5440b6f vs this branch, without and with the recorder and cached factor."""
        code = subprocess.run(['git', 'show', f'{RELEASE_COMMIT}:llama2/safedelta/safedelta_runner.py'],
                              cwd=ROOT, text=True, capture_output=True)
        if code.returncode:
            self.skipTest('Needs a full clone with the release commit')
        released = types.ModuleType('released_runner')
        with patch.dict(sys.modules, released_runner=released):
            exec(compile(code.stdout, 'released_runner', 'exec'), released.__dict__)
        for dtype in (torch.float16, torch.bfloat16):
            for width, block in ((21, 8), (32, 32)):
                g = torch.Generator().manual_seed(width)
                base = (torch.randn(16, width, generator=g) * .02).to(dtype)
                ft = (base.float() + torch.randn(16, width, generator=g) * .002).to(dtype)
                x = torch.randn(3, 40, width, generator=g)
                x[..., 0] = 0
                results = []
                for module, extra in ((released, False), (safedelta_runner, False), (safedelta_runner, True)):
                    layer, options, recorder = linear(base), {}, None
                    r = module.SafeDeltaRunner(layer, linear(ft))
                    for batch in x:
                        r.add_batch(batch, None)
                    if extra:
                        recorder = Recorder()
                        options = dict(factor=r.inverse_factor(r.H.clone(), .01), recorder=recorder)
                    state = torch.get_rng_state()
                    # The release synchronizes CUDA unconditionally; that has no numerical effect.
                    with patch('torch.cuda.synchronize'):
                        r.adjust_delta(.5, blocksize=block, percdamp=.01, **options)
                    self.assertTrue(torch.equal(state, torch.get_rng_state()))
                    results.append(layer.weight.detach().clone())
                self.assertFalse(torch.equal(results[0], base))
                for other in results[1:]:
                    self.assertTrue(torch.equal(results[0], other))
                # The release has no hook, so recover its mask from where it wrote the tuned values.
                mask = torch.cat([t['mask'] for t in recorder.tiles], 1)
                self.assertTrue(torch.equal(results[0][mask], ft[mask]))
                self.assertTrue(mask.any() and not mask.all())

    def test_budget_is_half_the_cutoff_sum(self):
        """Keep only column 0, whose K_00 = U_00^2: its exact cost is half of what is charged."""
        x = torch.randn(80, 12, generator=torch.Generator().manual_seed(0))
        x[:, 0] *= .1  # make column 0 the cheapest, so it is accepted first
        raw, meta = 2 * x.T @ x / 80, {}
        u = safedelta_runner.SafeDeltaRunner.inverse_factor(raw.clone(), .01, metadata=meta)
        ft = torch.full((1, 12), .25)
        r = official_replay(torch.zeros(1, 12), ft, u, 100., 'cpu')
        tile, = r['tiles']
        self.assertEqual(tile['mask'].nonzero()[:, 1].tolist(), [0])
        curve = costs.factor(costs.damped(raw, meta['damped_diag'], 'cpu'))
        joint = costs.joint_rows(ft, tile['mask'], curve, 't')[0].item()
        self.assertAlmostEqual(joint / (tile['row_charge'].item() / 2), 1., places=5)
        closed = prescribed_cutoffs(u, 1, 100., r['tiles'])[0]
        self.assertAlmostEqual(closed / tile['cutoff'], 1., places=5)

    def test_group_of_four_omits_interactions(self):
        """The release's cost can exceed exact column-by-column compensation for the same mask."""
        raw, diag, u = random_curvature(40, 200)
        g = torch.Generator().manual_seed(3)
        base = torch.randn(24, 40, generator=g) * .02
        ft = base + torch.randn(24, 40, generator=g) * .01
        r = official_replay(base, ft, u, 20., 'cpu')
        mask = torch.cat([t['mask'] for t in r['tiles']], 1)
        self.assertTrue(torch.equal(r['pre'][mask], r['ft_delta'][mask]))
        curve = costs.factor(costs.damped(raw, diag, 'cpu'))
        joint = costs.joint_rows(ft - base, mask, curve, 't')[0]
        seq = costs.sequential_rows(ft - base, mask, curve.U)
        comp = costs.quadratic_rows(r['pre'], curve.H)
        self.assertTrue((joint <= seq * (1 + 1e-9)).all())
        self.assertTrue((joint <= comp * (1 + 1e-6)).all())
        self.assertGreater((comp.sum() / seq.sum()).item(), 1.01)


    def test_fp32_asymmetry_of_the_gram_matrix(self):
        """Some BLAS builds and GPUs return X^T X with FP32 rounding differences across the diagonal."""
        raw, diag, _ = random_curvature(40, 200)
        g = torch.Generator().manual_seed(0)
        raw = raw * (1 + (torch.rand(40, 40, generator=g) - .5) * 2.4e-7)
        self.assertFalse(torch.equal(raw, raw.T))
        delta, mask = torch.randn(24, 40, generator=g) * .01, torch.zeros(24, 40, dtype=torch.bool)
        mask[:, :25] = True
        h = costs.damped(raw, diag, 'cpu')
        joint, info = costs.joint_rows(delta, mask, costs.factor(h), 't')
        self.assertLess(info['max_free_gradient'], 1e-14)
        plain = raw.double()
        plain.diagonal().copy_(diag)
        a, b = costs.quadratic_rows(delta, h), costs.quadratic_rows(delta, plain)
        self.assertTrue(torch.allclose(a, b, rtol=1e-13, atol=0))


class MatrixAudit(unittest.TestCase):
    def setUp(self):
        self.raw, self.diag, self.u = random_curvature(48, 200, dead=(5,))
        g = torch.Generator().manual_seed(1)
        self.base = (torch.randn(20, 48, generator=g) * .02).to(torch.bfloat16)
        self.ft = (self.base.float() + torch.randn(20, 48, generator=g) * .002).to(torch.bfloat16).half()

    def test_full_audit(self):
        m = make_matrix(self.base, self.ft, self.raw, self.diag, self.u)
        r = audit_matrix(m, 'llama2', .5, 'cpu', rows=7)
        a = r['matrix']
        self.assertEqual(a['numerical_status'], 'ok')
        self.assertEqual((a['mask_source'], a['kept_violations_pre'], a['kept_violations_stored']),
                         ('verified_replay', 0, 0))
        self.assertLessEqual(a['joint_cost'], a['comp_cost'])
        self.assertLessEqual(a['joint_cost'], a['sequential_cost'] * (1 + 1e-12))
        # Direct trace definition, independently of the chunked implementation.
        h = costs.damped(self.raw, self.diag, 'cpu')
        d = m.stored.double() - self.base.double()
        self.assertAlmostEqual(a['stored_cost'] / (torch.trace(d @ h @ d.T).item() / 2), 1, places=10)
        self.assertEqual(len(r['rows']), 7)
        self.assertEqual([x['row'] for x in r['rows']],
                         [x['row'] for x in audit_matrix(m, 'llama2', .5, 'cpu', rows=7)['rows']])

    def test_changed_checkpoint_is_not_trusted(self):
        m = make_matrix(self.base, self.ft, self.raw, self.diag, self.u)
        m.stored[0, 0] += 1
        a = encode(audit_matrix(m, 'llama2', .5, 'cpu', rows=3)['matrix'])
        self.assertIn('replay_differs_from_checkpoint', a['flags'])
        self.assertEqual(a['replay_mismatched_entries'], 1)
        self.assertNotIn('comp_cost', a)            # exported as 'unavailable'
        self.assertGreater(a['stored_cost'], 0)     # still measurable from the file on disk

    def test_no_edit_and_unobserved_module(self):
        base = self.base.half()
        zero = torch.zeros(48, 48)
        meta = {}
        u = safedelta_runner.SafeDeltaRunner.inverse_factor(zero.clone(), .01, metadata=meta)
        m = make_matrix(base, base.clone(), zero, meta['damped_diag'], u, tokens=0)
        r = audit_matrix(m, 'olmoe', .5, 'cpu', rows=2)
        a = encode(r['matrix'])
        self.assertIn('unobserved_module', a['flags'])
        self.assertIn('zero_stored_cost', a['flags'])
        self.assertEqual(a['joint_over_sum'], 'undefined')
        self.assertEqual(r['rows'][0]['numerical_status'], 'zero_edit_on_kept_set')

    def test_singular_curvature_keeps_the_stored_cost(self):
        m = make_matrix(self.base, self.ft, self.raw, self.diag, self.u)
        m.diagonal = torch.zeros_like(self.diag)
        a = encode(audit_matrix(m, 'llama2', .5, 'cpu', rows=2)['matrix'])
        self.assertIn('not_positive_definite', a['numerical_status'])
        self.assertIn('stored_cost', a)

    def test_ratio_conventions(self):
        self.assertTrue(math.isnan(costs.ratio(0., 0.)))
        self.assertEqual(costs.ratio(1., 0.), math.inf)
        self.assertIsNone(costs.ratio(None, 1.))
        d = distribution(['1.0', '3.0', 'inf', 'undefined', 'unavailable'])
        self.assertEqual((d['n'], d['finite'], d['infinite'], d['undefined'], d['unavailable'], d['median']),
                         (5, 2, 1, 1, 1, 2.))


if __name__ == '__main__':
    unittest.main()
