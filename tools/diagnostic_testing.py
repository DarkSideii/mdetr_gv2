#!/usr/bin/env python3
"""Inspect evaluator behavior, cached predictions, and augmented training samples. Optional
isolated training probes test memorization and synthetic-data effects.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import shutil
import sys
import textwrap
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
CACHE_VERSION = 1
KS = (100, 300, 500)


def get(mapping: dict, path: str, default=None):
    for key in path.split('.'):
        if not isinstance(mapping, dict) or key not in mapping:
            return default
        mapping = mapping[key]
    return mapping


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def new_dir(path: Path) -> Path:
    path = path.expanduser().resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                    encoding='utf-8')


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def array(value, dtype=None) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def ious(a, b) -> np.ndarray:
    a, b = array(a, np.float64).reshape(-1, 4), array(b, np.float64).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(rb - lt, 0).prod(axis=-1)
    area_a = np.maximum(a[:, 2:] - a[:, :2], 0).prod(axis=-1)
    area_b = np.maximum(b[:, 2:] - b[:, :2], 0).prod(axis=-1)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def xywh(box) -> list[float]:
    x0, y0, x1, y1 = map(float, box)
    return [x0, y0, max(0., x1 - x0), max(0., y1 - y0)]


def safe_mean(values) -> float | None:
    values = array(values, np.float64)
    values = values[np.isfinite(values) & (values >= 0)]
    return float(values.mean()) if values.size else None


def score_values(stage: dict, mode: str = 'product') -> np.ndarray:
    phrase = array(stage['phrase'], float)
    if mode == 'phrase':
        return phrase
    if mode == 'foreground':
        return 1. - array(stage['no_object'], float)
    if mode in {'product', 'objectness'}:
        if stage.get('objectness') is None:
            raise ValueError('Learned queries have no encoder-seed objectness; use phrase scoring.')
        obj = array(stage['objectness'], float)
        return phrase * obj if mode == 'product' else obj
    raise ValueError(f'Unknown score mode: {mode}')


def order_for(stage: dict, k: int | None = None, mode: str = 'product') -> np.ndarray:
    order = np.argsort(-score_values(stage, mode), kind='stable')
    order = order[array(stage['labels'], int)[order] >= 0]
    return order if k is None else order[:k]


def greedy_matches(stage: dict, gt: dict, k: int | None = None,
                   threshold: float = .5, mode: str = 'product') -> tuple[np.ndarray, np.ndarray]:
    order = order_for(stage, k, mode)
    labels, targets = array(stage['labels'], int), array(gt['labels'], int)
    overlaps = ious(stage['boxes'], gt['boxes'])
    matched = np.full(len(labels), -1, dtype=int)
    used = np.zeros(len(targets), dtype=bool)
    for p in order:
        candidates = np.flatnonzero((targets == labels[p]) & ~used & (overlaps[p] >= threshold))
        if candidates.size:
            g = candidates[np.argmax(overlaps[p, candidates])]
            matched[p], used[g] = g, True
    return matched, used


def maximum_matches(stage: dict, gt: dict, *, class_aware: bool, threshold: float) -> int:
    from scipy.optimize import linear_sum_assignment
    overlaps = ious(stage['boxes'], gt['boxes'])
    if not overlaps.size:
        return 0
    allowed = overlaps >= threshold
    if class_aware:
        allowed &= array(stage['labels'], int)[:, None] == array(gt['labels'], int)[None, :]
    # Cardinality first, overlap only breaks ties. Not a deployable metric.
    r, c = linear_sum_assignment(-allowed.astype(float) - overlaps / (min(overlaps.shape) + 1))
    return int(allowed[r, c].sum())


def nms_indices(stage: dict, threshold: float, mode: str = 'product') -> np.ndarray:
    order = order_for(stage, mode=mode)
    boxes, labels = array(stage['boxes']), array(stage['labels'])
    kept = []
    while order.size:
        p, rest = int(order[0]), order[1:]
        kept.append(p)
        overlap = ious(boxes[p:p+1], boxes[rest])[0]
        order = rest[(labels[rest] != labels[p]) | (overlap <= threshold)]
    return np.asarray(kept, dtype=int)


def export_predictions(records: list[dict], mode: str = 'product', nms: float | None = None,
                       stage_name: str = 'decoder') -> list[dict]:
    results = []
    for record in records:
        stage = record['stages'][stage_name]
        scores = score_values(stage, mode)
        keep = np.arange(len(scores)) if nms is None else nms_indices(stage, nms, mode)
        for i in keep:
            label = int(stage['labels'][i])
            if label < 0:
                continue
            results.append(dict(image_id=record['image_id'], category_id=label + 1,
                                bbox=xywh(stage['boxes'][i]), score=float(scores[i])))
    return results


def coco_eval(ground_truth: dict, predictions: list[dict], max_dets: int = 100):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = deepcopy(ground_truth)
        gt.dataset.setdefault('info', {})
        gt.createIndex()
        if predictions:
            dt = gt.loadRes(deepcopy(predictions))
        else:
            dt = COCO()
            dt.dataset = dict(images=deepcopy(gt.dataset['images']),
                              categories=deepcopy(gt.dataset['categories']), annotations=[])
            dt.createIndex()
        ev = COCOeval(gt, dt, iouType='bbox')
        ev.params.maxDets = [1, 10, max_dets]
        ev.evaluate()
        ev.accumulate()
    precision = ev.eval['precision']  # IoU, recall, category, area, maxDets
    per_class = []
    for j, category_id in enumerate(ev.params.catIds):
        cat = gt.cats[category_id]
        values = precision[:, :, j, 0, -1]
        per_class.append(dict(class_id=int(category_id) - 1, **{'class': cat['name']},
                              AP=safe_mean(values),
                              AP50=safe_mean(values[np.isclose(ev.params.iouThrs, .5)]),
                              AP75=safe_mean(values[np.isclose(ev.params.iouThrs, .75)])))
    all_values = precision[:, :, :, 0, -1]
    summary = dict(AP=safe_mean(all_values),
                   AP50=safe_mean(all_values[np.isclose(ev.params.iouThrs, .5)]),
                   AP75=safe_mean(all_values[np.isclose(ev.params.iouThrs, .75)]),
                   AR=safe_mean(ev.eval['recall'][:, :, 0, -1]),
                   max_dets_per_image_category=max_dets)
    for name, area in [('APS', 1), ('APM', 2), ('APL', 3)]:
        summary[name] = safe_mean(precision[:, :, :, area, -1])
    return summary, per_class, ev


def perfect_predictions(gt: dict) -> list[dict]:
    return [dict(image_id=a['image_id'], category_id=a['category_id'],
                 bbox=list(a['bbox']), score=1.) for a in gt['annotations']]


def required_cap(gt: dict) -> int:
    counts = Counter((a['image_id'], a['category_id']) for a in gt['annotations'])
    return max(100, max(counts.values(), default=0))


def oracle_outputs(targets: list[dict], captions: list[str], offsets: torch.Tensor,
                   valid: torch.Tensor, classes: tuple[str, ...]) -> dict:
    from src.engine.evaluator import build_caption_class_token_masks
    device = offsets.device
    n = max(len(t['labels']) for t in targets)
    logits = torch.full((len(targets), n, valid.shape[1] + 1), -40., device=device)
    logits[:, :, -1] = 40.
    boxes = torch.zeros((len(targets), n, 4), device=device)
    active = torch.zeros((len(targets), n), dtype=torch.bool, device=device)
    for b, target in enumerate(targets):
        masks = build_caption_class_token_masks(captions[b], classes, offsets[b], valid[b])
        for q, cid in enumerate(target['labels'].tolist()):
            if cid not in masks or not masks[cid].any():
                raise ValueError(f'Ground-truth class {classes[cid]!r} has no caption tokens.')
            unique = masks[cid].clone()
            for other, mask in masks.items():
                if other != cid:
                    unique &= ~mask
            if not unique.any():
                raise ValueError(f'No exclusive token for class {classes[cid]!r}; inspect class masks.')
            logits[b, q, :] = -40.
            logits[b, q, :-1][unique] = 40.
            boxes[b, q] = target['boxes'][q].to(device)
            active[b, q] = True
    return dict(pred_boxes=boxes, pred_token_logits=logits,
                pred_objectness=torch.full((len(targets), n), 20., device=device),
                query_mask=active, text_offsets=offsets, valid_token_mask=valid)


def cmd_sanity(args) -> None:
    from src.data.ontologies import get_ontology
    from src.engine.evaluator import CocoHBBAccumulator
    import re
    out = new_dir(args.out)
    classes = get_ontology(args.dataset).classes
    # Artificial offsets test conversion/mapping; collect also tests actual CLIP offsets.
    caption = '; '.join(classes) + '.'
    spans = [(m.start(), m.end()) for m in re.finditer(r'[\w]+', caption)]
    offsets = torch.tensor([[(0, 0), *spans, (0, 0)]])
    valid = torch.ones(offsets.shape[:2], dtype=torch.bool)
    valid[:, [0, -1]] = False
    abs_boxes, labels = [], []
    for i in range(len(classes)):
        x, y = 12 + (i % 3) * 215, 15 + (i // 3) * 210
        abs_boxes.append([x, y, x + 61, y + 93])
        labels.append(i)
    a = torch.tensor(abs_boxes, dtype=torch.float32)
    boxes = torch.cat(((a[:, :2] + a[:, 2:]) / 2, a[:, 2:] - a[:, :2]), 1) / 704
    target = dict(image_id=torch.tensor(1), file_name='control.png', boxes_abs=a, boxes=boxes,
                  labels=torch.tensor(labels), difficulty=torch.zeros(len(labels), dtype=torch.long))
    direct = dict(images=[dict(id=1, file_name='control.png', width=704, height=704)],
                  categories=[dict(id=i+1, name=c) for i, c in enumerate(classes)],
                  annotations=[dict(id=i+1, image_id=1, category_id=i+1, bbox=xywh(b),
                                    area=(b[2]-b[0])*(b[3]-b[1]), iscrowd=0, ignore=0)
                               for i, b in enumerate(abs_boxes)])
    preds = perfect_predictions(direct)
    direct_result, _, _ = coco_eval(direct, preds)
    outputs = oracle_outputs([target], [caption], offsets, valid, classes)
    accumulator = CocoHBBAccumulator(image_size=704, ontology_classes=classes)
    accumulator.update(outputs=outputs, targets=[target], captions=[caption])
    pipeline_result = accumulator.compute(silent=True)
    check = []
    for name, result in [('direct_COCO', direct_result), ('repository_pipeline', pipeline_result)]:
        passed = all(result.get(k) is not None and result[k] > .999 for k in ('AP', 'AP50', 'AP75'))
        check.append(dict(test=name, passed=passed, **result))
    for pred, expected in zip(accumulator.predictions, preds):
        if (pred['image_id'] != expected['image_id'] or pred['category_id'] != expected['category_id']
                or not np.allclose(pred['bbox'], expected['bbox'], atol=1e-3)):
            raise RuntimeError('Repository export changed a known box, image ID, or class ID.')
    for name in ('wrong_classes', 'shifted_boxes', 'high_score_background'):
        bad = deepcopy(preds)
        if name == 'wrong_classes':
            for p in bad:
                p['category_id'] = p['category_id'] % len(classes) + 1
        elif name == 'shifted_boxes':
            for p in bad:
                p['bbox'][0] += 100
        else:
            bad = [dict(image_id=1, category_id=i+1, bbox=[680, 680, 10, 10], score=1.1)
                   for i in range(len(classes))] + bad
        result, _, _ = coco_eval(direct, bad)
        check.append(dict(test=name, passed=result['AP'] < .99, **result))
    write_json(out / 'sanity.json', check)
    for row in check:
        print(f"{row['test']}: {'PASS' if row['passed'] else 'FAIL'} | AP={row['AP']:.6f}")
    if not all(row['passed'] for row in check):
        raise RuntimeError('Evaluator sanity check failed. Stop before checkpoint analysis.')


def cmd_snapshot(args) -> None:
    source = args.checkpoint.expanduser().resolve()
    destination = args.output.expanduser().resolve()
    if source == destination or destination.exists():
        raise ValueError('Snapshot must be a new file, not the training checkpoint.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        wrote = False
        before = source.stat()
        try:
            with source.open('rb') as src, destination.open('xb') as dst:
                wrote = True
                shutil.copyfileobj(src, dst, 1024 * 1024)
            after = source.stat()
            if (before.st_size, before.st_mtime_ns, before.st_ino) != (
                    after.st_size, after.st_mtime_ns, after.st_ino):
                raise RuntimeError('Checkpoint was being updated.')
            saved = torch.load(destination, map_location='cpu', weights_only=True, mmap=True)
            if not {'model', 'config', 'data_split'}.issubset(saved):
                raise ValueError('Expected a repository training checkpoint.')
            print(f"Snapshot saved: {destination}\nPhase: {saved.get('phase')} | "
                  f"epoch: {saved.get('phase_epoch', -1) + 1} | sha256: {sha256(destination)}")
            return
        except Exception:
            if wrote:
                destination.unlink(missing_ok=True)
            if not wrote or attempt == 2:
                raise
            time.sleep(2)


def load_inputs(args, out: Path):
    from src.build import build_dataloaders
    from src.data.holdout import check_checkpoint_split
    checkpoint_path = args.checkpoint.expanduser().resolve()
    cp = torch.load(checkpoint_path, map_location='cpu', weights_only=True, mmap=True)
    if not {'model', 'config', 'data_split'}.issubset(cp):
        raise ValueError('Checkpoint lacks model/config/data_split. Do not bypass split validation.')
    config = deepcopy(cp['config'])
    if args.data_root:
        config['data']['root'] = str(args.data_root.expanduser().resolve())
    real_root = Path(config['data']['root']).expanduser().resolve()
    training_root = Path(get(config, 'training.output_dir', 'outputs/run')).expanduser().resolve()
    if out.is_relative_to(real_root) or out.is_relative_to(training_root):
        raise ValueError('Diagnostic output must be outside the real dataset and original training output.')
    config.setdefault('training', {}).update(output_dir=str(out / 'loader_state'), workers=0)
    saved_split = training_root / 'train_val_split.json'
    if saved_split.is_file():
        destination = out / 'loader_state' / 'train_val_split.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(saved_split, destination)
    train_loader, val_loader = build_dataloaders(config)
    check_checkpoint_split(cp, val_loader.dataset.split_metadata)
    if val_loader.dataset.role != 'val' or val_loader.dataset.transforms.train:
        raise ValueError('Expected a real-only, non-augmented validation holdout.')
    provenance = dict(checkpoint=str(checkpoint_path), checkpoint_sha256=sha256(checkpoint_path),
                      checkpoint_phase=cp.get('phase'), checkpoint_epoch=cp.get('phase_epoch', -1) + 1,
                      recorded_metrics=cp.get('validation_metrics', {}),
                      query_mode=get(config, 'model.query_mode', 'dynamic'),
                      real_split=deepcopy(val_loader.dataset.split_metadata),
                      data_root=str(train_loader.dataset.root), torch_version=str(torch.__version__),
                      code_sha256={name: sha256(REPO / name) for name in (
                          'src/engine/evaluator.py', 'src/engine/trainer.py', 'src/data/synthetic.py',
                          'src/data/captions.py', 'src/models/queries/dynamic_queries.py',
                          'src/models/queries/learned_queries.py', 'src/models/mdetr_gv2.py',
                          'src/models/transformer/point_decoder.py', 'src/models/heads.py',
                          'src/losses/criterion.py')
                          if (REPO / name).is_file()})
    return cp, config, train_loader, val_loader, provenance


def fixed_view(dataset, indices=None):
    from src.data.transforms import GroundingTransforms
    return dataset.subset(list(range(len(dataset))) if indices is None else indices,
                          role=dataset.role,
                          transforms=GroundingTransforms(image_size=dataset.image_size, train=False,
                                                         mean=dataset.transforms.mean,
                                                         std=dataset.transforms.std),
                          caption_policy='first', split_metadata=dataset.split_metadata)


def selected_indices(dataset, count: int, seed: int, *, simple: bool = False) -> list[int]:
    if count <= 0 or count >= len(dataset):
        return list(range(len(dataset)))
    from src.data.box_format import parse_hbb_annotation
    candidates, class_sets, sizes = [], {}, {}
    for i, r in enumerate(dataset.records):
        b, names, _ = parse_hbb_annotation(r.annotation_path, allowed_classes=dataset.ontology.classes,
                                           image_size=(dataset.image_size, dataset.image_size))
        if simple and (len(names) > 20 or not len(names)):
            continue
        candidates.append(i)
        class_sets[i], sizes[i] = set(names), len(b)
    if len(candidates) < count:
        raise ValueError(f'Only {len(candidates)} eligible images for requested sample of {count}.')
    rng = random.Random(seed)
    rng.shuffle(candidates)
    chosen = []
    frequency = Counter(c for i in candidates for c in class_sets[i])
    for c in sorted(frequency, key=lambda c: (frequency[c], c)):
        if len(chosen) < count and not any(c in class_sets[i] for i in chosen):
            chosen.append(next(i for i in candidates if c in class_sets[i] and i not in chosen))
    for i in [min(candidates, key=sizes.get), max(candidates, key=sizes.get), *candidates]:
        if len(chosen) >= count:
            break
        if i not in chosen:
            chosen.append(i)
    return sorted(chosen)


def loader_for(dataset, batch_size: int, *, shuffle: bool = False, seed: int = 42):
    from src.data.collate import collate_grounding_batch
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      collate_fn=collate_grounding_batch, drop_last=False,
                      generator=torch.Generator().manual_seed(seed))


def device_and_precision(args, config):
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; use --device cpu for CPU-capable tests.')
    precision = args.precision or get(config, 'training.precision', 'fp32')
    if device.type != 'cuda':
        precision = 'fp32'
    return device, precision


def autocast(device, precision):
    if device.type != 'cuda' or precision == 'fp32':
        return nullcontext()
    return torch.autocast('cuda', dtype={'fp16': torch.float16, 'bf16': torch.bfloat16}[precision])


def load_model(cp: dict, config: dict, device):
    from src.build import build_model
    construction = deepcopy(config)
    construction.setdefault('model', {}).setdefault('backbone', {})['pretrained'] = False
    model = build_model(construction)
    from src.utils.query_checkpoint import load_query_model_state
    load_query_model_state(model, cp)
    return model.to(device).eval()


def pack_stage(boxes, logits, objectness, offsets, valid, caption, target, classes, size,
               query_indices) -> dict:
    from src.engine.evaluator import build_caption_class_token_masks
    from src.data.phrase_token_targets import char_spans_to_token_mask
    from src.losses.box_ops import normalized_cxcywh_to_absolute_xyxy
    if not torch.isfinite(boxes).all() or (objectness is not None and not torch.isfinite(objectness).all()):
        raise ValueError('Non-finite model boxes/objectness.')
    probabilities = logits.float().softmax(-1)
    if not torch.isfinite(probabilities).all():
        raise ValueError('Non-finite token probabilities.')
    masks = build_caption_class_token_masks(caption, classes, offsets, valid)
    scores = torch.full((len(boxes), len(classes)), -1., device=boxes.device, dtype=probabilities.dtype)
    for cid, mask in masks.items():
        scores[:, cid] = probabilities[:, :-1][:, mask].sum(-1)
    phrase, labels = scores.max(-1)
    labels = labels.masked_fill(phrase < 0, -1)
    raw = normalized_cxcywh_to_absolute_xyxy(boxes, size)
    masked = logits[:, :-1].masked_fill(~valid[None, :], torch.finfo(logits.dtype).min)
    masked_p = torch.cat((masked, logits[:, -1:]), -1).float().softmax(-1)
    token_confidence, token_id = masked_p[:, :-1].max(-1)
    gt_masks = char_spans_to_token_mask(target['phrase_spans'].to(offsets.device), offsets, valid)
    token_hits = gt_masks[:, token_id].T
    top_token_classes = torch.full_like(labels, -1)
    for cid, mask in masks.items():
        belongs = mask[token_id]
        top_token_classes[belongs & (top_token_classes == -1)] = cid
    return dict(boxes=raw.clamp(0, size - 1).detach().float().cpu(),
                raw_boxes=raw.detach().float().cpu(), labels=labels.detach().cpu(),
                phrase=phrase.detach().float().cpu(), phrase_scores=scores.detach().float().cpu(),
                objectness=objectness.sigmoid().detach().float().cpu() if objectness is not None else None,
                no_object=probabilities[:, -1].detach().float().cpu(),
                invalid_token_mass=probabilities[:, :-1][:, ~valid].sum(-1).detach().float().cpu(),
                token_confidence=token_confidence.detach().float().cpu(),
                token_id=token_id.detach().cpu(), token_class=top_token_classes.detach().cpu(),
                token_hits=token_hits.detach().cpu(), query_indices=query_indices.detach().cpu())


@torch.no_grad()
def collect_pass(model, dataset, device, precision: str, batch_size: int):
    from src.engine.evaluator import CocoHBBAccumulator, build_caption_class_token_masks
    from src.utils import move_targets_to_device
    classes, size = dataset.ontology.classes, dataset.image_size
    query_mode = getattr(model, 'query_mode', 'dynamic')
    acc = CocoHBBAccumulator(image_size=size, ontology_classes=classes)
    gold = CocoHBBAccumulator(image_size=size, ontology_classes=classes)
    records, token_rows = [], []
    paths = {r.image_id: r for r in dataset.records}
    if len(paths) != len(dataset.records):
        raise ValueError('Duplicate image IDs in the evaluated dataset; COCO results would be invalid.')
    model.eval()
    for samples, targets, captions in tqdm(loader_for(dataset, batch_size), desc='Inference', unit='batch'):
        targets = move_targets_to_device(targets, device)
        with autocast(device, precision):
            outputs = model(samples.to(device), captions)
        acc.update(outputs=outputs, targets=targets, captions=captions)
        oracle = oracle_outputs(targets, captions, outputs['text_offsets'],
                                outputs['valid_token_mask'], classes)
        gold.update(outputs=oracle, targets=targets, captions=captions)
        enc = outputs['encoder_outputs']
        for b, (target, caption) in enumerate(zip(targets, captions)):
            offsets, valid = outputs['text_offsets'][b], outputs['valid_token_mask'][b]
            image_id = int(target['image_id'])
            source = paths[image_id]
            if target['file_name'] != source.image_path.name:
                raise ValueError('Target image ID/filename mapping disagrees with the dataset record.')
            active = torch.nonzero(outputs['query_mask'][b], as_tuple=False).flatten()
            dense_active = torch.nonzero(enc['query_mask'][b], as_tuple=False).flatten()
            selected = None
            stages = {}
            common = dict(offsets=offsets, valid=valid, caption=caption, target=target,
                          classes=classes, size=size)
            if query_mode == 'dynamic':
                tlogits = enc['pred_token_logits'][b, dense_active]
                valid_logits = tlogits[:, :-1].masked_fill(~valid[None], torch.finfo(tlogits.dtype).min)
                p = torch.cat((valid_logits, tlogits[:, -1:]), -1).softmax(-1)
                ranking = enc['pred_objectness'][b, dense_active].sigmoid() * p[:, :-1].max(-1).values
                ranked_dense = dense_active[torch.argsort(ranking, descending=True)]
                selected = outputs['selected_encoder_indices'][b, active]
                if len(set(selected.tolist())) != len(selected):
                    raise ValueError('Active decoder queries reuse an identical dense index.')
                for name, idx in [('dense_top300', ranked_dense[:300]),
                                  ('dense_top500', ranked_dense[:500]), ('selected_seeds', selected)]:
                    stages[name] = pack_stage(enc['pred_boxes'][b, idx], enc['pred_token_logits'][b, idx],
                                             enc['pred_objectness'][b, idx], query_indices=idx, **common)
            stages['decoder'] = pack_stage(outputs['pred_boxes'][b, active],
                                           outputs['pred_token_logits'][b, active],
                                           outputs['pred_objectness'][b, active] if selected is not None else None,
                                           query_indices=active, **common)
            if selected is not None and not torch.allclose(
                    outputs['pred_objectness'][b, active], enc['pred_objectness'][b, selected]):
                raise ValueError('Final objectness is no longer the selected encoder score; review diagnostic adapter.')
            gt = dict(boxes=target['boxes_abs'].detach().float().cpu(),
                      labels=target['labels'].detach().cpu(), difficulty=target['difficulty'].detach().cpu())
            if not np.allclose(array(target['boxes'])[:, :2] * size,
                               (array(gt['boxes'])[:, :2] + array(gt['boxes'])[:, 2:]) / 2, atol=1e-3):
                raise ValueError('GT normalized cxcywh and absolute xyxy disagree.')
            records.append(dict(image_id=image_id, file_name=target['file_name'], image_path=str(source.image_path),
                                image_sha256=sha256(source.image_path), caption=caption, gt=gt, stages=stages,
                                active_queries=len(active), dense_candidates=len(dense_active),
                                max_query_slots=int(outputs['query_mask'].shape[1]),
                                annotation_sha256=sha256(source.annotation_path)))
            masks = build_caption_class_token_masks(caption, classes, offsets, valid)
            for cid in sorted(set(target['labels'].tolist())):
                mask = masks.get(cid)
                if mask is None or not mask.any():
                    raise ValueError(f'{target["file_name"]}: no tokens for target class {classes[cid]}')
                indices = torch.nonzero(mask, as_tuple=False).flatten().tolist()
                text_spans = [caption[int(offsets[j, 0]):int(offsets[j, 1])] for j in indices]
                collisions = [classes[k] for k, other in masks.items() if k != cid and (mask & other).any()]
                token_rows.append(dict(image=target['file_name'], **{'class': classes[cid]},
                                       tokens=json.dumps(text_spans, ensure_ascii=False),
                                       token_indices=json.dumps(indices),
                                       overlapping_class_masks=json.dumps(collisions)))
    if not records:
        raise ValueError('No images collected.')
    ground_truth = deepcopy(acc.ground_truth)
    official = acc.compute(silent=True)
    own = export_predictions(records, mode='phrase')
    if len(own) != len(acc.predictions):
        raise ValueError('Diagnostic export count differs from the repository evaluator.')
    for x, y in zip(own, acc.predictions):
        if (x['image_id'] != y['image_id'] or x['category_id'] != y['category_id']
                or not np.allclose(x['bbox'], y['bbox'], atol=1e-3)
                or not np.isclose(x['score'], y['score'], atol=1e-6, rtol=1e-4)):
            raise ValueError('Diagnostic export differs from repository class/box/score conversion.')
    cap = required_cap(gold.ground_truth)
    oracle_result, _, _ = coco_eval(gold.ground_truth, gold.predictions, cap)
    if oracle_result['AP'] is None or oracle_result['AP'] < .999:
        raise RuntimeError(f'Ground-truth oracle with real CLIP offsets failed: {oracle_result}')
    return dict(version=CACHE_VERSION, scoring='phrase', query_mode=query_mode, classes=list(classes), image_size=size, records=records,
                ground_truth=ground_truth, repository_metrics=official, oracle_metrics=oracle_result,
                token_mapping=token_rows)


def cmd_collect(args) -> None:
    out = new_dir(args.out)
    seed_all(args.seed)
    cp, config, train, val, provenance = load_inputs(args, out)
    chosen = val.dataset if args.split == 'val' else train.dataset
    chosen = fixed_view(chosen, selected_indices(chosen, args.limit, args.seed))
    device, precision = device_and_precision(args, config)
    model = load_model(cp, config, device)
    cache = collect_pass(model, chosen, device, precision, args.batch_size)
    cache['provenance'] = dict(**provenance, split=args.split, precision=precision,
                               image_count=len(chosen), caption_policy='first', stochastic_augmentation=False)
    torch.save(cache, out / 'predictions.pt')
    write_json(out / 'collection.json', dict(**cache['provenance'], repository_metrics=cache['repository_metrics'],
                                            oracle_metrics=cache['oracle_metrics']))
    write_csv(out / 'token_mapping.csv', cache['token_mapping'])
    print('Repository metrics:', json.dumps(cache['repository_metrics']))
    print('Real-caption oracle:', json.dumps(cache['oracle_metrics']))
    print(f'Cache: {out / "predictions.pt"}')


def load_cache(path: Path) -> dict:
    cache = torch.load(path.expanduser(), map_location='cpu', weights_only=True)
    if cache.get('version') != CACHE_VERSION:
        raise ValueError('Unsupported diagnostic cache version.')
    return cache


def cache_score_mode(cache: dict) -> str:
    """Caches without scoring metadata retain their original product ranking."""
    return cache.get("scoring", "product")


def recall_tables(cache: dict):
    classes, records = cache['classes'], cache['records']
    totals = np.zeros(len(classes), dtype=int)
    for r in records:
        totals += np.bincount(array(r['gt']['labels'], int), minlength=len(classes))
    stage_rows, per_class = [], []
    for stage_name in records[0]['stages']:
        budgets = (100, 300, None) if stage_name == 'dense_top300' else (*KS, None)
        if stage_name == 'decoder' and cache.get('query_mode') == 'learned':
            budgets = (100, None)
        for k in budgets:
            found = np.zeros(len(classes), dtype=int)
            token_covered = cls_covered = 0
            for record in records:
                stage, gt = record['stages'][stage_name], record['gt']
                mode = cache_score_mode(cache) if stage_name == 'decoder' else 'product'
                _, used = greedy_matches(stage, gt, k, mode=mode)
                found += np.bincount(array(gt['labels'], int)[used], minlength=len(classes))
                order = order_for(stage, k, mode=mode)
                ov = ious(stage['boxes'][order], gt['boxes'])
                cls_hit = array(stage['labels'], int)[order, None] == array(gt['labels'], int)[None]
                cls_covered += int(((ov >= .5) & cls_hit).any(0).sum())
                raw_ov = ious(stage['raw_boxes'][order], gt['boxes'])
                token_covered += int(((raw_ov >= .5) & array(stage['token_hits'], bool)[order]).any(0).sum())
            macro = float((found[totals > 0] / totals[totals > 0]).mean())
            stage_rows.append(dict(stage=stage_name, K='all' if k is None else k,
                                   micro_one_to_one_recall=float(found.sum() / totals.sum()),
                                   macro_one_to_one_recall=macro,
                                   class_any_match_coverage=float(cls_covered / totals.sum()),
                                   token_any_match_coverage_unclipped=float(token_covered / totals.sum())))
            if stage_name == 'decoder' and k in KS:
                for c, label in enumerate(classes):
                    per_class.append(dict(class_id=c, **{'class': label}, K=k,
                                          ground_truth=int(totals[c]), matched=int(found[c]),
                                          recall=float(found[c] / totals[c]) if totals[c] else None))
    ceilings = []
    for stage_name in records[0]['stages']:
        for threshold in (.5, .75):
            for class_aware in (False, True):
                matched = sum(maximum_matches(r['stages'][stage_name], r['gt'],
                                              class_aware=class_aware, threshold=threshold) for r in records)
                ceilings.append(dict(stage=stage_name, IoU=threshold, class_aware=class_aware,
                                     oracle_maximum_matching_recall=matched / int(totals.sum())))
    return stage_rows, per_class, ceilings


def prediction_audit(cache: dict):
    rows, query_rows = [], []
    classes = cache['classes']
    for r in cache['records']:
        stage, gt = r['stages']['decoder'], r['gt']
        mode = cache_score_mode(cache)
        matches, _ = greedy_matches(stage, gt, mode=mode)
        stage_scores = score_values(stage, mode)
        overlap = ious(stage['boxes'], gt['boxes'])
        gt_labels, labels = array(gt['labels'], int), array(stage['labels'], int)
        ranks_by_class = Counter()
        disagreement = 0
        for rank, p in enumerate(order_for(stage, mode=mode), 1):
            c = int(labels[p])
            ranks_by_class[c] += 1
            best = int(overlap[p].argmax())
            same = overlap[p, gt_labels == c]
            same_best = float(same.max()) if same.size else 0.
            best_iou = float(overlap[p, best])
            if matches[p] >= 0:
                status = 'TP'
            elif same_best >= .5:
                status = 'duplicate'
            elif best_iou >= .5:
                status = 'wrong_class'
            elif best_iou >= .1:
                status = 'localization'
            else:
                status = 'background'
            token_class = int(stage['token_class'][p])
            disagreement += token_class != c
            rows.append(dict(image=r['file_name'], image_id=r['image_id'], query=int(stage['query_indices'][p]),
                              rank=rank, class_rank=ranks_by_class[c], inside_COCO100=ranks_by_class[c] <= 100,
                              **{'class': classes[c]}, score=float(stage_scores[p]),
                              phrase=float(stage['phrase'][p]),
                              objectness=float(stage['objectness'][p]) if stage.get('objectness') is not None else None,
                              no_object=float(stage['no_object'][p]),
                              invalid_token_mass=float(stage['invalid_token_mass'][p]),
                              top_token_class=classes[token_class] if token_class >= 0 else 'non_class_token',
                              best_iou=best_iou, best_same_class_iou=same_best,
                              best_gt_class=classes[int(gt_labels[best])],
                              width=float(stage['boxes'][p, 2] - stage['boxes'][p, 0]),
                              height=float(stage['boxes'][p, 3] - stage['boxes'][p, 1]),
                              box_was_clipped=not bool(torch.allclose(stage['boxes'][p], stage['raw_boxes'][p])),
                              status=status))
        query_rows.append(dict(image=r['file_name'], objects=len(gt_labels),
                                active_queries=r['active_queries'], maximum_slots=r['max_query_slots'],
                                dense_candidates=r['dense_candidates'],
                                phrase_argmax_vs_top_token_disagreements=disagreement))
    groups = defaultdict(list)
    for row in rows:
        if row['inside_COCO100']:
            groups[row['status']].append(row)
    summaries = []
    for status, group in sorted(groups.items()):
        summary = dict(status=status, predictions=len(group))
        for name in ('score', 'phrase', 'objectness', 'no_object', 'best_iou'):
            values = [r[name] for r in group if r[name] is not None]
            if values:
                p10, median, p90 = map(float, np.percentile(values, [10, 50, 90]))
            else:
                p10 = median = p90 = None  # Not applicable; never invent seed objectness.
            summary.update({name + '_p10': p10, name + '_median': median, name + '_p90': p90})
        summaries.append(summary)
    return rows, query_rows, summaries


def cmd_analyze(args) -> None:
    out = new_dir(args.out)
    cache = load_cache(args.cache)
    gt, records = cache['ground_truth'], cache['records']
    sweep, baseline_classes = [], None
    mode = cache_score_mode(cache)
    variants = [('current', mode, None, 100), ('phrase_only', 'phrase', None, 100),
                ('legacy_product', 'product', None, 100),
                ('objectness_only', 'objectness', None, 100), ('foreground_only', 'foreground', None, 100),
                ('current_nms_050', mode, .5, 100), ('current_nms_070', mode, .7, 100),
                ('phrase_nms_050', 'phrase', .5, 100), ('current_maxDets300', mode, None, 300)]
    has_objectness = all(r['stages']['decoder'].get('objectness') is not None for r in records)
    skipped_variants = [v[0] for v in variants if not has_objectness and v[1] in {'product', 'objectness'}]
    if cache.get('query_mode') == 'learned':
        skipped_variants.extend(v[0] for v in variants if v[3] > 100)
    variants = [v for v in variants if v[0] not in skipped_variants]
    for name, mode, nms, cap in tqdm(variants, desc='Cached score tests', unit='test'):
        metrics, categories, _ = coco_eval(gt, export_predictions(records, mode, nms), cap)
        if name == 'current':
            baseline_classes = categories
            for key in ('AP', 'AP50', 'AP75'):
                if not np.isclose(metrics[key], cache['repository_metrics'][key], atol=1e-6):
                    raise RuntimeError(f'Cached {key} differs from the repository evaluator. Stop.')
        sweep.append(dict(variant=name, score=mode, nms=nms, **metrics))
    stage_rows, recalls, ceilings = recall_tables(cache)
    lookup = {(r['class_id'], r['K']): r for r in recalls}
    per_class = []
    for row in baseline_classes:
        c = row['class_id']
        entry = dict(**row, validation_objects=lookup[c, 100]['ground_truth'],
                     R100_global=lookup[c, 100]['recall'])
        if cache.get('query_mode') != 'learned':
            entry.update(R300_global=lookup[c, 300]['recall'], R500_global=lookup[c, 500]['recall'])
        per_class.append(entry)
    predictions, queries, confidence = prediction_audit(cache)
    direct, _, ev = coco_eval(gt, perfect_predictions(gt), required_cap(gt))
    if direct['AP'] is None or direct['AP'] < .999:
        raise RuntimeError('Direct ground-truth oracle failed on this cached dataset. Stop.')
    ignored = sum(bool(a.get('ignore')) for group in ev._gts.values() for a in group)
    requested_ignore = sum(bool(a.get('ignore')) for a in gt['annotations'])
    write_csv(out / 'score_sweep.csv', sweep)
    write_csv(out / 'per_class.csv', per_class)
    write_csv(out / 'stage_recall.csv', stage_rows)
    write_csv(out / 'oracle_matching.csv', ceilings)
    write_csv(out / 'prediction_audit.csv', predictions)
    write_csv(out / 'confidence_summary.csv', confidence)
    write_csv(out / 'query_counts.csv', queries)
    write_csv(out / 'token_mapping.csv', cache['token_mapping'])
    write_json(out / 'summary.json', dict(provenance=cache['provenance'], direct_oracle=direct,
                                        skipped_variants=skipped_variants,
                                        real_caption_pipeline_oracle=cache['oracle_metrics'],
                                        score_sweep=sweep, per_class=per_class, stage_recall=stage_rows,
                                        annotation_ignore_requested=requested_ignore,
                                        annotation_ignore_effective=ignored,
                                        recall_rule='Global top-K per image; score-ordered, class-aware one-to-one at IoU 0.5.',
                                        oracle_rule='Maximum-cardinality diagnostic matching, not a deployable score.',
                                        audit_rule='All non-crowd annotations; error labels are diagnostic heuristics.'))
    print('\nVariant                       AP       AP50     AP75')
    for row in sweep:
        print(f"{row['variant']:<28} {row['AP']:.4f}   {row['AP50']:.4f}   {row['AP75']:.4f}")
    if requested_ignore != ignored:
        print(f'WARNING: {requested_ignore} annotations request ignore, but this COCO version ignores {ignored}.')
    print(f'Reports: {out}')


def font(size=14):
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default()


def draw_boxes(image: Image.Image, boxes, labels: list[str], colors) -> Image.Image:
    result = image.convert('RGB').copy()
    draw = ImageDraw.Draw(result)
    label_font = font(12)
    for b, label, color in zip(array(boxes).reshape(-1, 4), labels, colors):
        x0, y0, x1, y1 = map(float, b)
        if x1 <= x0 or y1 <= y0:
            continue
        draw.rectangle((x0, y0, x1, y1), outline=color, width=2)
        x, y = max(0, min(x0, image.width - 180)), max(0, y0 - 16)
        draw.text((x, y), label, fill=color, font=label_font, stroke_width=1, stroke_fill='black')
    return result


def save_panels(path: Path, left: Image.Image, right: Image.Image, title: str, caption: str) -> None:
    lines = textwrap.wrap(caption, width=155) or ['']
    width, height = left.width + right.width, max(left.height, right.height)
    canvas = Image.new('RGB', (width, height + 38 + 20 * len(lines)), 'white')
    canvas.paste(left, (0, 30))
    canvas.paste(right, (left.width, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), title, fill='black', font=font(15))
    for j, line in enumerate(lines):
        draw.text((8, height + 36 + j * 20), line, fill='black', font=font(14))
    canvas.save(path, quality=95)


def cmd_visualize(args) -> None:
    out = new_dir(args.out)
    cache = load_cache(args.cache)
    records, classes = cache['records'], cache['classes']
    count = min(args.count, len(records))
    counts = Counter(int(c) for r in records for c in r['gt']['labels'])
    chosen = []
    for c in sorted(counts, key=lambda c: (counts[c], c)):
        if len(chosen) >= count:
            break
        pool = [i for i, r in enumerate(records) if c in r['gt']['labels'].tolist() and i not in chosen]
        if pool:
            chosen.append(pool[0])
    candidates = sorted(range(len(records)), key=lambda i: len(records[i]['gt']['labels']))
    for i in [*candidates[:2], *candidates[-2:], *random.Random(args.seed).sample(range(len(records)), len(records))]:
        if len(chosen) >= count:
            break
        if i not in chosen:
            chosen.append(i)
    notes = []
    colors = {'TP': 'lime', 'duplicate': 'orange', 'wrong_class': 'magenta', 'FP': 'red'}
    for position, index in enumerate(chosen, 1):
        r = records[index]
        path = Path(r['image_path'])
        if sha256(path) != r['image_sha256']:
            raise ValueError(f'Image changed after caching: {path}')
        with Image.open(path) as im:
            image = im.convert('RGB')
        gt, stage = r['gt'], r['stages']['decoder']
        left = draw_boxes(image, gt['boxes'], [classes[int(c)] for c in gt['labels']], ['cyan'] * len(gt['labels']))
        mode = cache_score_mode(cache)
        matches, _ = greedy_matches(stage, gt, mode=mode)
        stage_scores = score_values(stage, mode)
        ov = ious(stage['boxes'], gt['boxes'])
        gt_labels = array(gt['labels'], int)
        keep = order_for(stage, args.topk, mode=mode)
        texts, strokes = [], []
        for rank, p in enumerate(keep, 1):
            c = int(stage['labels'][p])
            same = ov[p, gt_labels == c]
            if matches[p] >= 0:
                status = 'TP'
            elif same.size and same.max() >= .5:
                status = 'duplicate'
            elif ov[p].max() >= .5:
                status = 'wrong_class'
            else:
                status = 'FP'
            texts.append(f'{rank} {classes[c]} s={stage_scores[p]:.3f} IoU={ov[p].max():.2f}')
            strokes.append(colors[status])
        right = draw_boxes(image, stage['boxes'][keep], texts, strokes)
        name = f'{position:02d}_{Path(r["file_name"]).stem}.jpg'
        save_panels(out / name, left, right,
                    f'GT (cyan) | top {len(keep)}: TP green, duplicate orange, wrong class magenta, other FP red',
                    r['caption'])
        notes.append(dict(image=r['file_name'], preview=name, caption=r['caption']))
    write_csv(out / 'images.csv', notes)
    print(f'Prediction panels: {out}')


def attach_supplement(config, train, val, args):
    from src.data.synthetic import attach_synthetic_data
    synthetic = config.setdefault('data', {}).setdefault('synthetic', {})
    for arg, key in [('synthetic_root', 'root'), ('synthetic_captions', 'captions'),
                     ('oversample_root', 'oversample_root')]:
        value = getattr(args, arg, None)
        if value:
            synthetic[key] = str(value.expanduser().resolve())
    if not synthetic.get('root') and not synthetic.get('oversample_root'):
        raise ValueError('No supplemental paths in checkpoint; provide --synthetic-root and/or --oversample-root.')
    combined, original_val = attach_synthetic_data(config, train, val, phase_name='diagnostic', resume=None)
    if original_val is not val or original_val.dataset is not val.dataset:
        raise RuntimeError('Synthetic attachment replaced the real validation loader.')
    if not hasattr(combined.dataset, 'datasets'):
        raise RuntimeError('No synthetic dataset was attached; check the installed synthetic loader.')
    return combined


def cmd_samples(args) -> None:
    from src.data.box_format import parse_hbb_annotation
    from dataclasses import asdict
    out = new_dir(args.out)
    seed_all(args.seed)
    _, config, train, val, provenance = load_inputs(args, out)
    combined = attach_supplement(config, train, val, args)
    roots = {str(Path(v).expanduser().resolve()): k for k, v in {
        'copy_paste': get(config, 'data.synthetic.root'),
        'oversample': get(config, 'data.synthetic.oversample_root')}.items() if v}
    summary = []
    for component, dataset in enumerate(combined.dataset.datasets):
        kind = 'real' if component == 0 else roots.get(str(dataset.root.resolve()), 'supplement')
        if not dataset.transforms.train:
            raise RuntimeError(f'Unexpected augmentation policy for {kind}.')
        indices = selected_indices(dataset, args.count, args.seed)
        for i in indices:
            r = dataset.records[i]
            with Image.open(r.image_path) as im:
                original = im.convert('RGB')
            boxes, names, difficulty = parse_hbb_annotation(r.annotation_path,
                                                            allowed_classes=dataset.ontology.classes,
                                                            image_size=original.size)
            left = draw_boxes(original, boxes, names, ['cyan'] * len(names))
            for repeat in range(args.repeats):
                seed_all(args.seed + i * 101 + repeat)
                dataset.set_epoch(repeat)
                tensor, target = dataset[i]
                b = target['boxes_abs']
                if (not torch.isfinite(tensor).all() or not torch.isfinite(b).all()
                        or (b < 0).any() or (b > dataset.image_size - 1).any()
                        or (b[:, 2:] <= b[:, :2]).any()):
                    raise ValueError(f'Invalid post-transform sample: {kind}/{r.image_path.name}')
                if target['class_names'] != names or not torch.equal(target['difficulty'], difficulty):
                    raise ValueError(f'Post-transform object inventory changed: {r.image_path.name}')
                mean, std = map(lambda x: torch.tensor(x)[:, None, None],
                                (dataset.transforms.mean, dataset.transforms.std))
                pixels = ((tensor.cpu() * std + mean).clamp(0, 1) * 255).round().byte()
                rendered = Image.fromarray(pixels.permute(1, 2, 0).numpy())
                right = draw_boxes(rendered, b, target['class_names'], ['lime'] * len(b))
                name = f'{kind}_{i:05d}_{repeat + 1}.jpg'
                save_panels(out / name, left, right, f'{kind}: disk image/HBBs | actual training tensor/HBBs',
                            target['caption'])
                summary.append(dict(kind=kind, image=str(r.image_path), preview=name,
                                    caption=target['caption'], objects=len(b)))
        write_json(out / f'{kind}_transforms.json', asdict(dataset.transforms))
    write_csv(out / 'samples.csv', summary)
    write_json(out / 'data_check.json', dict(**provenance, validation_images=len(val.dataset),
                                            validation_real_only=True,
                                            component_counts=[len(d) for d in combined.dataset.datasets]))
    print(f'Actual post-transform samples: {out}')


def gradient_stats(model) -> dict[str, float]:
    groups = defaultdict(list)
    for name, p in model.named_parameters():
        if p.grad is not None:
            groups[name.split('.')[0]].append(p.grad.detach().float().square().sum())
    return {f'grad_{name}': float(torch.stack(values).sum().sqrt().cpu())
            for name, values in groups.items()}


def run_probe(cp, config, training, evaluation, args, out: Path, *, memorize: bool):
    from src.build import build_criterion
    from src.engine.optim import build_optimizer
    from src.engine.trainer import build_training_phase, _capture_base_trainability, _set_phase_trainability
    from src.utils import move_targets_to_device
    seed_all(args.seed)
    device, precision = device_and_precision(args, config)
    model = load_model(cp, config, device)
    phase = build_training_phase(config, 'joint')
    base = _capture_base_trainability(model)
    _set_phase_trainability(model, phase, base)
    criterion = build_criterion(config).to(device)
    criterion.load_state_dict(cp.get('criterion', {}), strict=False)
    optimizer = build_optimizer(model, config)
    for group in optimizer.param_groups:
        scale = phase.decoder_lr_scale if group['side'] == 'decoder' else phase.encoder_lr_scale
        group['lr'] = group['base_lr'] * scale
    if len(training) < args.batch_size:
        raise ValueError('Diagnostic training set is smaller than the batch size.')
    from src.data.collate import collate_grounding_batch
    batches = DataLoader(training, batch_size=args.batch_size, shuffle=True, drop_last=True,
                         num_workers=0, collate_fn=collate_grounding_batch,
                         generator=torch.Generator().manual_seed(args.seed))
    iterator, epoch = iter(batches), 0
    if hasattr(training, 'set_epoch'):
        training.set_epoch(0)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and precision == 'fp16')
    write_json(out / 'probe_settings.json', dict(mode='memorize' if memorize else 'controlled_comparison',
               optimizer_updates=args.steps, batch_size=args.batch_size, accumulation=args.accumulation,
               training_images=len(training), evaluation_images=len(evaluation),
               normalization_only=memorize, model_eval_mode_during_fit=memorize,
               lr_policy='Constant configured group LRs with joint-phase multipliers, identical between arms.',
               learning_rates=[dict(component=g['component'], side=g['side'], lr=g['lr'])
                               for g in optimizer.param_groups]))
    log, gradient_log, last_cache = [], [], None

    def evaluate_at(step, loss=None):
        nonlocal last_cache
        last_cache = collect_pass(model, evaluation, device, precision, args.batch_size)
        last_cache['provenance'] = dict(split='tiny_train' if memorize else 'val',
                                       diagnostic_only=True, optimizer_updates=step,
                                       caption_policy='first', stochastic_augmentation=False)
        row = dict(update=step, train_loss=loss, **last_cache['repository_metrics'])
        log.append(row)
        write_csv(out / 'learning.csv', log)
        print(f"update={step} AP={row['AP']:.4f} AP50={row['AP50']:.4f} AP75={row['AP75']:.4f}")

    evaluate_at(0)
    window_loss, window_count = 0., 0
    for step in tqdm(range(1, args.steps + 1), desc='Memorize' if memorize else 'Control', unit='update'):
        model.train()
        _set_phase_trainability(model, phase, base)
        if memorize:
            model.eval()  # Deterministic fit: gradients on, dropout and BN-stat updates off.
        criterion.train()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.accumulation):
            try:
                samples, targets, captions = next(iterator)
            except StopIteration:
                epoch += 1
                if hasattr(training, 'set_epoch'):
                    training.set_epoch(epoch)
                iterator = iter(batches)
                samples, targets, captions = next(iterator)
            targets = move_targets_to_device(targets, device)
            with autocast(device, precision):
                outputs = model(samples.to(device), captions)
                losses = criterion(outputs, targets, loss_scales=phase.loss_scales)
                loss = losses['loss_total'] / args.accumulation
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at diagnostic update {step}.')
            scaler.scale(loss).backward()
            window_loss += float(losses['loss_total'].detach().cpu())
            window_count += 1
        scaler.unscale_(optimizer)
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            gradient_log.append(dict(update=step, **gradient_stats(model)))
            write_csv(out / 'gradients.csv', gradient_log)
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                             float(get(config, 'training.gradient_clip_norm', .1)),
                                             error_if_nonfinite=True)
        if step == 1 and not float(norm) > 0:
            raise RuntimeError('No gradient reached the trainable model.')
        scaler.step(optimizer)
        scaler.update()
        if step % args.eval_every == 0 or step == args.steps:
            evaluate_at(step, window_loss / max(window_count, 1))
            window_loss, window_count = 0., 0
    torch.save(last_cache, out / 'final_predictions.pt')
    write_json(out / 'result.json', dict(initial=log[0], final=log[-1],
                                        best_AP=max(float(r['AP']) for r in log), diagnostic_only=True))
    del model, criterion, optimizer
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return log


def cmd_memorize(args) -> None:
    out = new_dir(args.out)
    cp, config, train, _, provenance = load_inputs(args, out)
    chosen = selected_indices(train.dataset, args.count, args.seed, simple=True)
    tiny = fixed_view(train.dataset, chosen)
    write_csv(out / 'tiny_images.csv', [dict(image=str(r.image_path), caption=r.captions[0]) for r in tiny.records])
    write_json(out / 'source.json', provenance)
    run_probe(cp, config, tiny, tiny, args, out, memorize=True)


def cmd_control(args) -> None:
    out = new_dir(args.out)
    cp, config, train, val, provenance = load_inputs(args, out)
    combined = attach_supplement(config, train, val, args)
    evaluation = fixed_view(val.dataset)
    results = []
    for name, dataset in [('real_only', train.dataset), ('with_synthetic', combined.dataset)]:
        folder = out / name
        folder.mkdir()
        log = run_probe(cp, config, dataset, evaluation, args, folder, memorize=False)
        results.append(dict(arm=name, **log[-1]))
    write_csv(out / 'comparison.csv', results)
    write_json(out / 'source.json', provenance)
    print(f'Equal-update comparison: {out / "comparison.csv"}')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('snapshot', help='Copy a stable checkpoint without modifying the source.')
    s.add_argument('--checkpoint', required=True, type=Path)
    s.add_argument('--output', required=True, type=Path)
    s.set_defaults(func=cmd_snapshot)
    s = sub.add_parser('sanity', help='CPU-only perfect-prediction and negative evaluator controls.')
    s.add_argument('--dataset', choices=['dota', 'fair1m'], default='dota')
    s.add_argument('--out', type=Path, required=True)
    s.set_defaults(func=cmd_sanity)
    for name, func in [('collect', cmd_collect), ('samples', cmd_samples),
                       ('memorize', cmd_memorize), ('control', cmd_control)]:
        s = sub.add_parser(name)
        s.add_argument('--checkpoint', required=True, type=Path)
        s.add_argument('--data-root', type=Path)
        s.add_argument('--out', type=Path, required=True)
        s.add_argument('--seed', type=int, default=42)
        if name != 'samples':
            s.add_argument('--device', default='cuda')
            s.add_argument('--precision', choices=['fp32', 'bf16', 'fp16'])
            s.add_argument('--batch-size', type=int, default=1 if name == 'collect' else 2)
        if name == 'collect':
            s.add_argument('--split', choices=['val', 'train'], default='val')
            s.add_argument('--limit', type=int, default=0, help='0=all; limited samples cover classes and density.')
        if name in {'samples', 'control'}:
            s.add_argument('--synthetic-root', type=Path)
            s.add_argument('--synthetic-captions', type=Path)
            s.add_argument('--oversample-root', type=Path)
        if name in {'samples', 'memorize'}:
            s.add_argument('--count', type=int, default=4 if name == 'samples' else 12)
        if name == 'samples':
            s.add_argument('--repeats', type=int, default=2)
        if name in {'memorize', 'control'}:
            s.add_argument('--steps', type=int, default=500, help='Optimizer updates, not epochs.')
            s.add_argument('--eval-every', type=int, default=100)
            s.add_argument('--accumulation', type=int, default=1)
        s.set_defaults(func=func)
    for name, func in [('analyze', cmd_analyze), ('visualize', cmd_visualize)]:
        s = sub.add_parser(name)
        s.add_argument('--cache', type=Path, required=True)
        s.add_argument('--out', type=Path, required=True)
        if name == 'visualize':
            s.add_argument('--count', type=int, default=12)
            s.add_argument('--topk', type=int, default=20)
            s.add_argument('--seed', type=int, default=42)
        s.set_defaults(func=func)
    return p


def main(argv=None) -> int:
    p = parser()
    args = p.parse_args(argv)
    for name in ('batch_size', 'count', 'steps', 'eval_every', 'accumulation', 'repeats', 'topk'):
        if hasattr(args, name) and getattr(args, name) < 1:
            p.error(f'--{name.replace("_", "-")} must be positive.')
    if getattr(args, 'limit', 0) < 0:
        p.error('--limit must be nonnegative.')
    try:
        args.func(args)
    except KeyboardInterrupt:
        print('Interrupted. Original training files were not modified.', file=sys.stderr)
        return 130
    except (ValueError, RuntimeError, OSError, KeyError, ImportError) as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
