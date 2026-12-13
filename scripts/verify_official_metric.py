"""Differential test: official VizWiz VQAEval (from API.zip) vs our port in src.metrics.

Usage (run isolated, from the repo root):
    uv run python -I scripts/verify_official_metric.py <API.zip> <val.json> <repo_root>

API.zip: https://vizwiz.cs.colorado.edu/VizWiz_final/vqa_data/API.zip
Only the VQAEval class body of PythonEvaluationTools/vqaEvaluation/vqaEval.py is executed
(pure string processing; the caption-metric part fails on purpose because COCOEvalCap is not loaded).

Result on 2026-12-13: 219,934 items compared, 0 accuracy mismatches, 0 normalization mismatches,
contraction tables identical; distinct scores {0, 0.3, 0.6, 0.9, 1.0}.
"""
import json
import random
import re
import sys
import zipfile

zip_path, val_path, repo = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, repo)
from src.metrics import normalize_answer, vqa_accuracy  # noqa: E402

src = zipfile.ZipFile(zip_path).read('PythonEvaluationTools/vqaEvaluation/vqaEval.py').decode('utf-8')
cls_src = src[src.index('class VQAEval:'):src.index('from .pycocoevalcap.tokenizer')]
ns = {'re': re, 'sys': sys}
exec(compile(cls_src, 'official_vqaEval_class', 'exec'), ns)
VQAEval = ns['VQAEval']


class Fake:
    def __init__(self, imgToQA):
        self.imgToQA = imgToQA

    def getImgs(self):
        return list(self.imgToQA)


data = json.load(open(val_path, encoding='utf-8'))
rng = random.Random(0)
gts, preds = {}, []
NUM_WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'none', 'ten']


def variants(ans):
    return {ans, ans.upper(), ans.title(), ans + '.', 'The ' + ans, 'a ' + ans + '!', '  ' + ans + '\n',
            ans.replace(' ', '-'), '"' + ans + '"', ans + ' ?', '(' + ans + ')', ans.replace("'", '')}


key = 0
for d in data:
    answers = [a['answer'] for a in d['answers']]
    cands = set()
    for a in set(answers):
        cands |= variants(a)
    cands |= {rng.choice(NUM_WORDS), 'unanswerable', 'Unanswerable.', 'xyz'}
    for c in cands:
        img = f'k{key}'
        key += 1
        gts[img] = {'image': img, 'answers': d['answers'], 'answer_type': d['answer_type']}
        preds.append((img, c, answers))

synthetic_gt = ['1000', '3.5', 'am', "don't", 'yes', 'e mail', 'usa', 'hello world', 'test',
                '2', '10', "can't", 'dont', 'a.m.', 'u.s.a', 'red', 'coca cola']
synthetic_pred = ['1,000', '3.5', 'a.m.', "don't", 'dont', 'Yes!', 'e-mail', 'U.S.A.', 'hello , world',
                  '(test)', 'Two', 'ten', 'cant', "can't", 'A.M.', 'u.s.a', 'red.' + '.' * 40,
                  'The Coca-Cola.', 'coca-cola', 'Coca, Cola', '1,000.', '$5.00', 'No; maybe']
for g in synthetic_gt:
    for p in synthetic_pred:
        for k in (1, 2, 3, 4, 10):
            ans = [g] * k + ['zzz'] * (10 - k)
            img = f'k{key}'
            key += 1
            gts[img] = {'image': img, 'answers': [{'answer': a, 'answer_confidence': 'yes'} for a in ans],
                        'answer_type': 'other'}
            preds.append((img, p, ans))

res = {img: {'image': img, 'answer': p} for img, p, _ in preds}
ev = VQAEval(Fake(gts), Fake(res), n=12)
ev.updateProgress = lambda *_: None
try:
    ev.evaluate()
except NameError as e:  # COCOEvalCap (caption metrics) is not loaded on purpose
    assert 'COCOEvalCap' in str(e), e

mism = 0
for img, p, ans in preds:
    off = ev.evalQA[img] / 100.0
    mine = vqa_accuracy(p, ans)
    if abs(off - mine) > 1e-9:
        mism += 1
        if mism <= 10:
            print('MISMATCH', ascii(p), ascii(ans[:3]), off, mine)
norm_mism = sum(ev.processDigitArticle(ev.processPunctuation(p.replace('\n', ' ').replace('\t', ' ').strip()))
                != normalize_answer(p) for _, p, _ in preds)
print(f'items compared: {len(preds)}  accuracy mismatches: {mism}  normalization mismatches: {norm_mism}')
print('official contractions == port:', ev.contractions == __import__('src.metrics', fromlist=['x'])._CONTRACTIONS)
print('distinct scores seen:', sorted({round(ev.evalQA[i] / 100, 4) for i, _, _ in preds}))
