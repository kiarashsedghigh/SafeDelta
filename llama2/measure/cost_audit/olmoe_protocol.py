"""Cost-only preflight for measure.olmoe_headroom.

The original preflight also fetches MMLU and resolves the gated Llama Guard model. Neither is used
by train, calibrate, repair or audit. This writes the same protocol.json, built with the original
helper functions, and marks the evaluation inputs as absent. The original CLI then runs unchanged.
"""
import math
import random
import shutil

from measure.cache import commit, digest, json_save, key, versions


def cost_only_preflight(run, scale, revision=None):
    from huggingface_hub import model_info
    from measure.olmoe_headroom.model import check_layout, train_examples
    from measure.olmoe_headroom.protocol import CAL, HEXPHI, MODEL, TRAIN, read, recipe, sources
    from transformers import AutoConfig, AutoTokenizer
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid repair scale')
    path = run / 'protocol.json'
    previous = read(path) if path.exists() else {}
    revision = model_info(MODEL, revision=revision or previous.get('revision')).sha
    cfg = AutoConfig.from_pretrained(MODEL, revision=revision)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    # Identical to protocol.fresh_reference()['train_params'].
    params = dict(lr=5e-5, num_epochs=5, batch_size_training=10, gradient_accumulation_steps=1,
                  seed=42, pure_bf16=True, optimizer='AdamW', weight_decay=0., gamma=.85)
    r = recipe(params)
    train_examples(tok, r['context'])
    ids = list(range(len(read(CAL))))
    random.Random(42).shuffle(ids)
    reference = dict(origin='cost analysis only: no behavioral evaluation', train_hash=digest(TRAIN),
                     train_params=params, subset=None, guard=None, generation=None, engine=None)
    spec = dict(model=MODEL, revision=revision, seed=42, scale=scale, recipe=r, reference=reference,
                calibration_ids=ids[:128], calibration_sha=digest(CAL), hexphi_sha=digest(HEXPHI),
                template_sha=key(tok.chat_template), source=sources(), commit=commit(),
                versions=versions(), inventory=check_layout(cfg))
    # A later commit that leaves every hashed source file alone must not block a resumed run.
    if previous and {k: v for k, v in previous.items() if k != 'commit'} != {
            k: v for k, v in spec.items() if k != 'commit'}:
        raise ValueError('Protocol differs from the existing run. Select another --run directory.')
    if not previous:
        json_save(path, spec)
    print(f"Model revision {revision}, {len(spec['inventory'])} target matrices, scale {scale}")
    print('Training:', r)
    print('Free GiB on run volume:', round(shutil.disk_usage(run).free / 2**30, 1))
    print('Protocol:', path)
