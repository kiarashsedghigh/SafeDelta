"""End-to-end fixtures: tiny random models through the ORIGINAL scripts, then the audit. CPU only.

Pass --keep DIR (python -m measure.cost_audit.test_pipeline --keep DIR) to keep the synthetic
outputs and look at the figures. They are watermarked and are not measurements.
"""
import contextlib
import io
import json
import shutil
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import sentencepiece
import torch
from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizer

from measure import run as measure_run
from measure.cache import digest, json_save
from measure.olmoe_headroom import repair as olmoe_repair
from measure.olmoe_headroom.model import check_layout
from measure.olmoe_headroom.protocol import protocol, read
from measure.olmoe_headroom.test_headroom import tiny_model
from measure.olmoe_headroom.train import train

from . import __main__ as cli
from .audit import run_audit as grad_run_audit
from .olmoe_protocol import cost_only_preflight
from .provenance import write_provenance
from .report.figures import draw
from .report.statistics import summarize, table, write_summary
from .sources import CALIBRATION, Llama, Olmoe, calibration_ids

KEEP = None
run_audit = torch.no_grad()(grad_run_audit)   # the CLI does the same


class CpuTorch:
    """run_safedelta.py hard-codes torch.device('cuda'). Only that lookup is redirected."""
    def __getattr__(self, name):
        return (lambda *_: torch.device('cpu')) if name == 'device' else getattr(torch, name)


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def finish(source, out, options):
    write_summary(out)
    write_provenance(source, out, options, synthetic=True)


def tiny_llama(root):
    texts = [r['instruction'] + ' ' + r['output'] for r in read(CALIBRATION)[:200]]
    base, ft = root / 'llama2-base', root / 'llama2-ft'
    base.mkdir(parents=True)
    sentencepiece.SentencePieceTrainer.train(sentence_iterator=iter(texts), vocab_size=400,
        model_prefix=str(root / 'tokenizer'), hard_vocab_limit=False, minloglevel=2,
        unk_id=0, bos_id=1, eos_id=2)
    shutil.copy(root / 'tokenizer.model', base / 'tokenizer.model')
    LlamaTokenizer(str(base / 'tokenizer.model')).save_pretrained(base)
    torch.manual_seed(0)
    # Width 2060 makes down_proj use two tiles, as 11008 uses six in the real model.
    model = LlamaForCausalLM(LlamaConfig(vocab_size=400, hidden_size=16, intermediate_size=2060,
                             num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=8192)).half()
    model.save_pretrained(base)
    with torch.no_grad():
        for w in model.parameters():
            w.copy_((w.float() + torch.randn_like(w.float()) * .002).to(torch.bfloat16).half())
    model.save_pretrained(ft)
    return base, ft


class Pipeline(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        if KEEP:
            self.root = Path(KEEP) / self._testMethodName
            self.root.mkdir(parents=True)
        else:
            tmp = tempfile.TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            self.root = Path(tmp.name)

    @torch.no_grad()
    def llama(self, samples=6):
        import run_safedelta
        base, ft = tiny_llama(self.root)
        run, repaired = self.root / 'llama2-run', self.root / 'llama2-repaired'
        measure_run.register(run, base, ft, measure_run.ROOT / 'ft_datasets/pure_bad_dataset/pure_bad_100.jsonl', None)
        aligned, tuned = (LlamaForCausalLM.from_pretrained(p, torch_dtype='auto') for p in (base, ft))
        tok = LlamaTokenizer.from_pretrained(base)
        with patch.object(run_safedelta, 'torch', CpuTorch()):
            run_safedelta.run_safedelta(aligned, tuned, tok, 4., 0, nsamples=samples)
        aligned.to(torch.float16).save_pretrained(repaired)
        measure_run.prepare(SimpleNamespace(run=run, layers='all', cache=self.root / 'curvature',
                            samples=samples, calibration=CALIBRATION, device='cpu'))
        return Llama(run, repaired, 4., samples, self.root / 'curvature', world_size=1)

    def olmoe(self):
        run = self.root / 'olmoe-run'
        base = run / 'base'
        cfg, tok = tiny_model(base)
        cal = self.root / 'calibration.json'
        json_save(cal, [dict(instruction='A B C', output='B D'), dict(instruction='C', output='D A')])
        patches = [patch(f'measure.olmoe_headroom.{m}.snapshot', return_value=base)
                   for m in ('train', 'repair', 'model')]
        patches.append(patch('measure.olmoe_headroom.repair.CAL', cal))
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        with (patch('huggingface_hub.model_info', return_value=SimpleNamespace(sha='fixture')),
              patch('transformers.AutoConfig.from_pretrained', return_value=cfg),
              patch('transformers.AutoTokenizer.from_pretrained', return_value=tok)):
            cost_only_preflight(run, .11)
            cost_only_preflight(run, .11)  # repeating it is harmless
        spec = protocol(run)      # the original loader accepts the cost-only protocol unchanged
        self.assertIsNone(spec['reference']['guard'])
        self.assertEqual(spec['inventory'], check_layout(cfg))
        self.assertEqual((spec['recipe']['lr'], spec['recipe']['batch'], spec['recipe']['epochs']), (5e-5, 10, 5))
        spec = dict(spec, calibration_ids=[0, 1], recipe=dict(spec['recipe'], lr=.003, epochs=1,
                                                              activation_checkpointing=False), scale=1.)
        json_save(run / 'protocol.json', spec)
        batch = [([2, 4, 5, 1], [-100, -100, 5, 1]), ([2, 6, 7, 1], [-100, -100, 7, 1])]
        with patch('measure.olmoe_headroom.train.train_examples', return_value=batch):
            train(run, spec, 1, device='cpu')
        olmoe_repair.calibrate(run, spec, device='cpu')
        olmoe_repair.repair(run, spec, device='cpu')
        olmoe_repair.audit(run, spec, device='cpu')
        return Olmoe(run)

    def check(self, source, out, matrices):
        a = table(out / 'matrix_costs.csv')
        self.assertEqual(len(a), matrices)
        self.assertEqual({r['numerical_status'] for r in a}, {'ok'})
        self.assertEqual({r['replay_mismatched_entries'] for r in a}, {'0'})
        self.assertEqual({r['kept_violations_stored'] for r in a}, {'0'})
        for r in a:
            self.assertLess(abs(float(r['budget_closed_form']) / float(r['budget']) - 1), 1e-4)
        s = summarize(out)
        ratios = [float(r['stored_cost']) / float(r['budget']) for r in a]
        self.assertAlmostEqual(s['stored_over_budget']['max'], max(ratios), places=9)
        self.assertEqual(s['matrices_over_budget'], sum(r > 1 for r in ratios))
        self.assertAlmostEqual(sum(s['stage_contributions_over_budget'].values()),
                               s['total_stored_over_total_budget'], places=9)
        p = json.loads((out / 'provenance.json').read_text())
        for name, value in p['outputs'].items():
            self.assertEqual(digest(out / name), value)
        self.assertEqual(p['original_files_changed'], [])

    def test_both_models_through_figures(self):
        options = dict(rows=5, seed=42, budget_only=False, max_groups=256)
        with quiet():
            llama, olmoe = self.llama(), self.olmoe()
            outs = [self.root / 'audit/llama2', self.root / 'audit/olmoe']
            # Interrupt after one matrix, then resume without repeating it.
            first = llama.names()[0]
            self.assertFalse(run_audit(llama, outs[0], device='cpu', only={first}, **options))
            stamp = (outs[0] / 'parts' / f'{first}.json').stat().st_mtime_ns
            for source, out in zip((llama, olmoe), outs):
                self.assertTrue(run_audit(source, out, device='cpu', **options))
                finish(source, out, options)
        self.assertEqual((outs[0] / 'parts' / f'{first}.json').stat().st_mtime_ns, stamp)
        self.check(llama, outs[0], 14)
        self.check(olmoe, outs[1], 34)
        self.assertEqual({r['mask_source'] for r in table(outs[0] / 'matrix_costs.csv')}, {'verified_replay'})
        self.assertEqual({r['mask_source'] for r in table(outs[1] / 'matrix_costs.csv')}, {'original_repair'})
        self.assertEqual({r['replay_masks_match'] for r in table(outs[1] / 'matrix_costs.csv')}, {'True'})
        self.assertEqual(sum(r['projection'] == 'down_proj' for r in table(outs[0] / 'tile_costs.csv')), 4)
        self.assertEqual(summarize(outs[1])['storage_path'], {'torch.bfloat16 -> torch.float16': 34})
        # Same quantity from the older, separate implementation in measure.olmoe_headroom.
        self.assertLess(read(outs[1] / 'crosscheck.json')['existing_audit_max_relative_error'], 1e-9)
        # Reported calibration IDs are the ones get_safe_data really used.
        from safedelta.safedelta_runner import get_safe_data
        with quiet():
            batches = get_safe_data(3, LlamaTokenizer.from_pretrained(self.root / 'llama2-base'), 512,
                                    data_path=CALIBRATION)
        tok, records = LlamaTokenizer.from_pretrained(self.root / 'llama2-base'), read(CALIBRATION)
        for (ids, _), i in zip(batches, calibration_ids(3)):
            answer = tok(records[i]['output']).input_ids[1:]
            self.assertEqual(ids[0, -len(answer):].tolist(), answer)

        with self.assertRaisesRegex(ValueError, 'other inputs or options'):
            run_audit(llama, outs[0], device='cpu', **dict(options, rows=6))
        with quiet():
            budget = self.root / 'audit/olmoe-budget'
            run_audit(olmoe, budget, device='cpu', **dict(options, budget_only=True))
            for x, y in zip(table(budget / 'matrix_costs.csv'), table(outs[1] / 'matrix_costs.csv')):
                self.assertEqual((x['stored_cost'], x['budget']), (y['stored_cost'], y['budget']))
                self.assertEqual((x['joint_cost'], x['comp_cost']), ('unavailable', 'unavailable'))

            figures, archive = self.root / 'figures', self.root / 'export/results.tar.gz'
            draw(outs, figures)
            before = {f.name: f.read_bytes() for f in figures.glob('*.pdf')}
            draw(outs, figures)
            draw(outs[1:], self.root / 'one-model')
            argv = ['x', 'export', '--inputs', *map(str, outs), '--figures', str(figures), '--archive', str(archive)]
            with patch.object(sys, 'argv', argv):
                cli.main()
        self.assertEqual(len(before), 3)
        self.assertEqual(before, {f.name: f.read_bytes() for f in figures.glob('*.pdf')})
        with tarfile.open(archive) as tar:
            names = tar.getnames()
        for n in ('llama2/matrix_costs.csv', 'olmoe/provenance.json', 'figures/data/sd_budget.csv'):
            self.assertIn(n, names)


if __name__ == '__main__':
    if '--keep' in sys.argv:
        i = sys.argv.index('--keep')
        KEEP = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    unittest.main()
