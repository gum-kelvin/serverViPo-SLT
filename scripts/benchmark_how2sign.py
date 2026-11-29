"""Short, isolated loader and training-step benchmark on existing dev features."""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset
from dataset.loader_ft import PrecomputedFeatureDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--feature-root', required=True)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--prefetch', type=int, default=2)
    parser.add_argument('--steps', type=int, default=5)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--train', action='store_true')
    args = parser.parse_args()
    if args.workers < 0 or args.prefetch < 1 or args.steps < 1 or args.warmup < 0 or args.batch_size < 1:
        parser.error('workers must be nonnegative; prefetch, steps and batch size must be positive')
    root = Path(args.feature_root)
    with (root / 'configs/how2sign_edm.yaml').open() as f:
        run = yaml.safe_load(f)
    with (root / 'configs/How2Sign.yaml').open() as f:
        ds = yaml.safe_load(f)
    torch.manual_seed(0)
    np.random.seed(0)
    dataset = PrecomputedFeatureDataset(
        os.path.join(ds['feature_dir'], 'dev'), os.path.join(ds['sp_path'], 'dev'),
        ds['pose_path'], os.path.join(ds['mo_path'], 'dev'), mode='dev',
        include_sp=True, include_pose=False, include_mo=True, dataset='How2Sign', strict=True)
    sample_count = (args.steps + args.warmup) * args.batch_size
    if sample_count > len(dataset):
        raise ValueError('requested steps exceed the available dev samples')
    subset = Subset(dataset, range(sample_count))
    options = dict(batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                   collate_fn=dataset.collate_fn, pin_memory=False)
    if args.workers:
        options.update(prefetch_factor=args.prefetch, multiprocessing_context='spawn')
    loader = DataLoader(subset, **options)
    model = optimizer = None
    if args.train:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required for --train')
        from models.edm_ddp import EDM
        cfg = dict(run.get('llm_args', {}))
        cfg.update(llm=run['llm'], lang=ds['language'], include_sp=True, include_pose=False,
                   include_mo=True, sp_hidden_size=run['sp_hidden_size'],
                   pose_hidden_size=run['pose_hidden_size'], mo_hidden_size=run['mo_hidden_size'],
                   contrastive=False, include_ctc=False, llm_precision=run.get('llm_precision', 'fp32'),
                   gradient_checkpointing=False, ctc_weight=1.0, gloss_dict={}, dataset='How2Sign',
                   num_heads=run['temporal_args']['num_heads'], num_layers=run['temporal_args']['num_layers'],
                   pose_encoder_cfg={})
        # Some model constructors print diagnostics; reserve stdout for JSON.
        with redirect_stdout(sys.stderr):
            model = EDM(cfg).to('cuda:0').train()
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-5)
        torch.cuda.reset_peak_memory_stats()
    digest = hashlib.sha256()
    losses = []
    iterator = iter(loader)
    started = None
    for i in range(args.warmup + args.steps):
        if i == args.warmup:
            if args.train:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
        batch = next(iterator)
        sp, pose, mo, gloss, texts, english, sp_len, pose_len, mo_len = batch
        for tensor in (sp, mo, sp_len, mo_len):
            digest.update(tensor.contiguous().numpy().tobytes())
        digest.update(json.dumps(texts, ensure_ascii=False).encode())
        if args.train:
            optimizer.zero_grad(set_to_none=True)
            loss = model(sp.to('cuda:0'), pose, mo.to('cuda:0'), sp_len.to('cuda:0'),
                         pose_len, mo_len.to('cuda:0'), gloss, texts, english, warmup=False)
            if not torch.isfinite(loss):
                raise RuntimeError('non-finite loss')
            loss.backward()
            if not any(p.grad is not None for p in model.parameters()):
                raise RuntimeError('no gradients')
            optimizer.step()
            losses.append(float(loss.detach()))
    if args.train:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    # Exhaust the bounded iterator so workers finish cleanly.
    try:
        next(iterator)
    except StopIteration:
        pass
    del iterator
    del loader
    print(json.dumps({'workers': args.workers, 'prefetch': args.prefetch if args.workers else None,
                      'warmup_batches': args.warmup, 'measured_batches': args.steps,
                      'batch_size': args.batch_size, 'seconds': elapsed,
                      'samples_per_second': args.steps * args.batch_size / elapsed,
                      'input_digest_including_warmup': digest.hexdigest(), 'losses': losses,
                      'peak_allocated_bytes': torch.cuda.max_memory_allocated() if args.train else None,
                      'peak_reserved_bytes': torch.cuda.max_memory_reserved() if args.train else None,
                      'torch': torch.__version__, 'train': args.train}, indent=2), flush=True)


if __name__ == '__main__':
    main()
