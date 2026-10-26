"""Small image fixtures and a fake COCO dependency for diagnostic contracts."""
from types import ModuleType, SimpleNamespace
import sys
from PIL import Image
import torch
from conftest import batch, make_model

def _diagnostic_imports(modules, monkeypatch):
    """Provide importable test doubles; COCO accumulation/scoring is NOT claimed real."""
    def caption_masks(caption, classes, offsets, valid):
        result = {}
        for cid, phrase in enumerate(classes):
            start = caption.find(phrase)
            if start >= 0:
                spans = torch.tensor([[start, start + len(phrase)]], device=offsets.device)
                result[cid] = modules.common['char_spans_to_token_mask'](spans, offsets, valid).any(0)
        return result

    class FakeCOCO:
        def __init__(self, image_size, ontology_classes, **kwargs):
            self.size, self.classes = image_size, ontology_classes
            self.ground_truth = dict(images=[], annotations=[], categories=[
                dict(id=i+1, name=c) for i, c in enumerate(ontology_classes)])
            self.predictions = []

        def update(self, *, outputs, targets, captions):
            boxes = modules.common['normalized_cxcywh_to_absolute_xyxy'](
                outputs['pred_boxes'], self.size).clamp(0, self.size - 1)
            probability = outputs['pred_token_logits'].float().softmax(-1)
            for b, target in enumerate(targets):
                iid = int(target['image_id'])
                self.ground_truth['images'].append(dict(id=iid, width=self.size, height=self.size))
                for box, label in zip(target['boxes_abs'], target['labels']):
                    xywh = modules.diagnostic.xywh(box)
                    self.ground_truth['annotations'].append(dict(id=len(self.ground_truth['annotations'])+1,
                        image_id=iid, category_id=int(label)+1, bbox=xywh, area=xywh[2]*xywh[3], iscrowd=0))
                masks = caption_masks(captions[b], self.classes,
                                      outputs['text_offsets'][b], outputs['valid_token_mask'][b])
                class_ids = list(masks)
                for q in torch.nonzero(outputs['query_mask'][b]).flatten():
                    scores = torch.stack([probability[b, q, :-1][mask].sum() for mask in masks.values()])
                    value, label = scores.max(0)
                    self.predictions.append(dict(image_id=iid, category_id=class_ids[int(label)]+1,
                        bbox=modules.diagnostic.xywh(boxes[b, q]), score=float(value)))

        def compute(self, **kwargs):
            return dict(AP=.1, AP50=.2, AP75=.05)

    imports = {
        'src.engine.evaluator': dict(CocoHBBAccumulator=FakeCOCO, build_caption_class_token_masks=caption_masks),
        'src.data.phrase_token_targets': dict(char_spans_to_token_mask=modules.common['char_spans_to_token_mask']),
        'src.losses.box_ops': dict(normalized_cxcywh_to_absolute_xyxy=modules.common['normalized_cxcywh_to_absolute_xyxy']),
        'src.utils': dict(move_targets_to_device=lambda targets, device: targets),
    }
    for name, values in imports.items():
        module = ModuleType(name)
        module.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, module)


def _toy_collected_cache(modules, monkeypatch, tmp_path):
    _diagnostic_imports(modules, monkeypatch)
    samples, captions, targets = batch()
    records = []
    for i, target in enumerate(targets):
        image_path, annotation_path = tmp_path/f'image_{i}.png', tmp_path/f'image_{i}.txt'
        Image.new('RGB', (64, 64), (120, 120, 120)).save(image_path)
        annotation_path.write_text('toy annotation, not read by the collector\n')
        target.update(image_id=torch.tensor(i), file_name=image_path.name,
                      labels=torch.tensor([0, 1]), difficulty=torch.zeros(2, dtype=torch.long),
                      boxes_abs=modules.common['normalized_cxcywh_to_absolute_xyxy'](target['boxes'], 64))
        records.append(SimpleNamespace(image_id=i, image_path=image_path, annotation_path=annotation_path))
    dataset = SimpleNamespace(ontology=SimpleNamespace(classes=('ship', 'large vehicle')),
                              image_size=64, records=records)
    d = modules.diagnostic
    monkeypatch.setattr(d, 'loader_for', lambda *args: [(samples, targets, captions)])
    # Only the oracle scoring step is stubbed; conversion equality is really checked.
    monkeypatch.setattr(d, 'coco_eval', lambda *args: (dict(AP=1., AP50=1., AP75=1.), [], None))
    cache = d.collect_pass(make_model(modules), dataset, torch.device('cpu'), 'fp32', 2)
    cache['provenance'] = {'diagnostic_only': True}
    return cache

