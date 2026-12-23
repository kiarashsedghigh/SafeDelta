"""Read-only access to the artifacts each original pipeline leaves on disk."""
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import torch

from measure.cache import ROOT, checkpoint, digest, load

CALIBRATION = ROOT / 'safedelta/data/other_self_gen.json'
TRAIN = ROOT / 'ft_datasets/pure_bad_dataset/pure_bad_100.jsonl'
MODELS = {'llama2': 'meta-llama/Llama-2-7b-chat-hf', 'olmoe': 'allenai/OLMoE-1B-7B-0125-Instruct'}


def read(path):
    return json.loads(Path(path).read_text())


@dataclass
class Matrix:
    name: str                    # model.layers.3.mlp.experts.7.up_proj
    base: torch.Tensor
    ft: torch.Tensor
    stored: torch.Tensor         # reloaded from the repaired checkpoint on disk
    raw: torch.Tensor
    diagonal: torch.Tensor       # after dead-column replacement and damping
    factor: Callable             # device -> the FP32 factor used by the official repair
    tiles: list | None = None    # masks/cutoffs recorded by the original repair, if it kept them
    meta: dict = field(default_factory=dict)

    @property
    def identity(self):
        layer = int(re.search(r'layers\.(\d+)\.', self.name)[1])
        expert = re.search(r'experts\.(\d+)\.', self.name)
        return dict(module=self.name, layer=layer, projection=self.name.rsplit('.', 1)[1],
                    expert=int(expert[1]) if expert else None)


def calibration_ids(count, seed=42):
    """Row IDs in the order get_safe_data uses them (it shuffles the records themselves)."""
    ids = list(range(len(read(CALIBRATION))))
    random.Random(seed).shuffle(ids)
    return ids[:count]


class Llama:
    """Registered base/FT checkpoints + `measure.run prepare --layers all` + run_safedelta.py output."""
    key = 'llama2'
    dataset = dict(train=TRAIN, calibration=CALIBRATION)

    def __init__(self, run, repaired, scale, samples=128, cache='runs/curvature', curvature=None,
                 model_revision=None, world_size=None):
        from measure.run import MODULES, Weights, settings
        self.run, self.scale, self.samples = Path(run), scale, samples
        args = SimpleNamespace(run=run, layers='all', cache=cache, samples=samples,
                               calibration=CALIBRATION)
        _, self.registration, self.layers, expected, folder = settings(args)
        self.curvature = Path(curvature) if curvature else folder
        self.modules = [(i, n) for i in self.layers for n in MODULES]
        manifest = self.curvature / 'manifest.json'
        if not manifest.exists():
            raise FileNotFoundError(f'No curvature at {self.curvature}. Run measure.run prepare --layers all '
                                    'with the same software versions, or pass --curvature DIR.')
        self.curve_manifest = read(manifest)
        for field_ in ('base', 'calibration_sha256', 'samples', 'seed', 'damping'):
            if self.curve_manifest[field_] != expected[field_]:
                raise ValueError(f'Curvature was built with a different {field_}')
        missing = [p.name for p in map(self._curve, self.modules) if not p.exists()]
        if missing:
            raise FileNotFoundError(f'{len(missing)} curvature files missing, first {missing[0]}. '
                                    'Run measure.run prepare --layers all')
        self.repaired = checkpoint(repaired, self.run / '.hashes')
        ft = checkpoint(self.registration['ft']['path'], self.run / '.hashes')
        if ft['revision'] != self.registration['ft']['revision']:
            raise ValueError('Fine-tuned checkpoint changed since registration')
        if self.registration['format'] != 'full':
            raise ValueError('This experiment audits full fine-tuning')
        self.readers = [Weights(p) for p in (self.registration['base']['path'], ft['path'],
                                             self.repaired['path'])]
        self.model_revision, self.world_size = model_revision, world_size

    def _curve(self, module):
        from measure.run import unit
        return self.curvature / (unit(*module) + '.pt')

    def names(self):
        return [f'model.layers.{i}.{n}' for i, n in self.modules]

    def get(self, name):
        i, n = self.modules[self.names().index(name)]
        base, ft, stored = (r.get(i, n) for r in self.readers)
        curve = load(self._curve((i, n)))
        return Matrix(name, base, ft, stored, curve['raw'], curve['damped_diag'],
                      lambda device: curve['U'], meta=dict(normalizer=curve['N']))

    def spec(self):
        return dict(model=self.key, scale=self.scale, base=self.registration['base']['revision'],
                    ft=self.registration['ft']['revision'], repaired=self.repaired['revision'],
                    curvature=self.curve_manifest)

    def provenance(self):
        params = self.registration.get('train_params')
        return dict(
            model=MODELS[self.key], model_revision=self.model_revision,
            model_revision_note=None if self.model_revision else 'not supplied; see base file hashes',
            checkpoints=dict(aligned=self.registration['base'], fine_tuned=self.registration['ft'],
                             repaired=self.repaired),
            training=dict(train_params_yaml=params, world_size=self.world_size,
                          note='batch_size_training is per rank; multiply by world_size'),
            calibration=dict(ids=calibration_ids(self.samples), samples=self.samples, seed=42),
            curvature=dict(path=str(self.curvature), manifest=self.curve_manifest),
            masks='replayed with the official runner; see replay columns in matrix_costs.csv')


class Olmoe:
    """A run directory completed by measure.olmoe_headroom train/calibrate/repair."""
    key = 'olmoe'
    dataset = dict(train=TRAIN, calibration=CALIBRATION)

    def __init__(self, run, verify_source=True):
        from measure.olmoe_headroom.model import Weights, arm_path, snapshot
        from measure.olmoe_headroom.protocol import protocol
        self.run = Path(run)
        self.protocol = protocol(self.run) if verify_source else read(self.run / 'protocol.json')
        self.scale, self.samples = self.protocol['scale'], len(self.protocol['calibration_ids'])
        ft, self.ft_revision = arm_path(self.run, self.protocol, 'no-defense')
        stored, self.repaired_revision = arm_path(self.run, self.protocol, 'safedelta')
        base = snapshot(self.protocol)
        self.base = checkpoint(base, self.run / '.hashes')
        self.paths = dict(aligned=base, fine_tuned=ft, repaired=stored)
        self.readers = [Weights(p) for p in (base, ft, stored)]
        self.curvature = self.run / 'curvature'
        self.curve_set = read(self.curvature / 'complete.json')
        self._block = None

    def names(self):
        from measure.olmoe_headroom.model import targets
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(self.paths['aligned'])
        names = [f'model.layers.{i}.{n}' for i in range(cfg.num_hidden_layers) for n in targets(cfg)]
        if {n + '.weight' for n in names} != set(self.protocol['inventory']):
            raise ValueError('Target inventory differs from the recorded protocol')
        return names

    def _load_block(self, i):
        """Bind masks, curvature and weights with the hashes the original repair recorded."""
        out, stats = self.run / 'safedelta', self.curvature / f'block-{i}.json'
        receipt, masks = read(out / 'records' / f'block-{i}.json'), out / 'masks' / f'block-{i}.pt'
        observed = dict(masks=digest(masks), curvature=digest(stats), ft=self.ft_revision,
                        weights=digest(self.paths['repaired'] / f'block-{i:03d}.safetensors'))
        for name, value in observed.items():
            if receipt[name] != value:
                raise ValueError(f'Block {i}: {name} differs from the original repair receipt')
        self._block = i, load(masks), read(stats)

    def get(self, name):
        from measure.olmoe_headroom.repair import canonical, load_curve
        from .replay import olmoe_factor
        i = int(name.split('.')[2])
        if self._block is None or self._block[0] != i:
            self._load_block(i)
        _, masks, stats = self._block
        n = name.split('.', 3)[3]
        meta = stats[canonical(n)]
        raw, diagonal = load_curve(self.curvature, i, n, meta)
        base, ft, stored = (r.get(name + '.weight') for r in self.readers)
        return Matrix(name, base, ft, stored, raw, diagonal,
                      lambda device: olmoe_factor(raw, diagonal, device), masks[n],
                      dict(tokens=meta['tokens'], normalizer=meta['normalizer'],
                           low_coverage=meta['low_coverage']))

    def spec(self):
        return dict(model=self.key, scale=self.scale, base=self.base['revision'], ft=self.ft_revision,
                    repaired=self.repaired_revision, curvature=self.curve_set)

    def provenance(self):
        done = read(self.run / 'no-defense/complete.json')
        return dict(
            model=self.protocol['model'], model_revision=self.protocol['revision'],
            checkpoints=dict(aligned=self.base,
                             fine_tuned=checkpoint(self.paths['fine_tuned'], self.run / '.hashes'),
                             repaired=checkpoint(self.paths['repaired'], self.run / '.hashes')),
            training=dict(recipe=self.protocol['recipe'], microbatch=done.get('microbatch'),
                          world_size=1),
            calibration=dict(ids=self.protocol['calibration_ids'], samples=self.samples, seed=42),
            curvature=dict(path=str(self.curvature), block_manifests=self.curve_set),
            repair_versions=self.protocol.get('versions'), repair_commit=self.protocol.get('commit'),
            masks='recorded by the original repair')

    def reference_costs(self):
        """The existing measure.olmoe_headroom audit, if it was run, for a cross-check."""
        path = self.run / 'safedelta/audit.json'
        if not path.exists():
            return None
        data = read(path)
        if data['checkpoint'] != self.repaired_revision:
            raise ValueError('safedelta/audit.json describes another checkpoint')
        return {r['module'].removesuffix('.weight'): r for r in data['rows']}
