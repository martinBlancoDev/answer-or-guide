"""Evaluation metrics: official VizWiz/VQA accuracy (primary), a lenient accuracy (secondary),
abstention, hallucination, guidance, assistance.

Where the VQA accuracy code comes from
--------------------------------------
``normalize_answer`` / ``vqa_accuracy`` are a faithful Python-3 port of the official VizWiz-VQA
evaluation code, ``PythonEvaluationTools/vqaEvaluation/vqaEval.py`` in the "example code" archive
linked from https://vizwiz.org/tasks-and-datasets/vqa/ (archive:
https://vizwiz.cs.colorado.edu/VizWiz_final/vqa_data/API.zip ; file author Qing Li; file date in
the zip 2023-03-16). That file is itself derived from the VQA API ``vqaEval.py``
(https://github.com/GT-Vision-Lab/VQA, PythonEvaluationTools/vqaEvaluation/vqaEval.py,
author Aishwarya Agrawal), which carries the BSD 2-clause license reproduced below. The VizWiz
archive ships no license for vqaEval.py itself [VERIFY], so we do not vendor the file: the
normalization tables below are copied (as the BSD license permits, with notice) and the scoring
loop is re-implemented. Verification: the six normalization constants (contractions, number map,
articles, punctuation list, both regexes) were compared with the official file by static parsing
(``ast.literal_eval``; identical), the scoring loop was compared by reading, and
``tests/test_metrics.py`` checks hand-computed values. An execution-based differential test
against the official class was not run [VERIFY].

Behaviour of the official VizWiz code (reproduced exactly, including quirks):
  1. The prediction is ALWAYS normalized: newlines/tabs -> space, strip, then
     ``process_punctuation`` and ``process_digit_article``.
  2. The 10 ground-truth answers are NOT normalized (compared verbatim). VizWiz GT answers are
     already normalized: on val, only 4 of 43,190 GT answers change under normalization.
  3. Leave-one-out by position: for each of the 10 annotators i, count matches among the other
     9 answers; acc_i = min(1, #matches / 3); the item score is the mean of the 10 acc_i.
     Hence with k of 10 humans giving the predicted answer: k=0 -> 0, 1 -> 0.3, 2 -> 0.6,
     3 -> 0.9, >=4 -> 1.0.
  4. Quirks kept on purpose: the period regex ``(?!<=\\d)(\\.)(?!\\d)`` is a negative *lookahead*
     for the literal "<=" (intended as a lookbehind), and ``re.UNICODE`` (=32) is passed as the
     ``count`` argument of ``sub`` (at most 32 periods removed). The contractions table of the
     VizWiz file uses the typographic apostrophe U+2019 in 112 of 120 entries (e.g. "dont" ->
     "don\\u2019t"), unlike the VQA original; we use the VizWiz table verbatim.
  Differences from the VQA-v2 code (for reference only): VQA normalizes prediction AND GT, and
  only when the 10 GT answers are not all identical; it does leave-one-out by dict equality.

Definitions used in this project (all configurable where noted)
---------------------------------------------------------------
Item = one VizWiz question. Gold: ``answerable`` (dataset flag), 10 GT answers, and the set of
crowd "present" flaws (passed in; threshold owned by Track A, see docs/dataset_card.md).
Prediction: a ``Parsed`` (src/prompts.py).

- Abstain decision: ``abstain = parsed.can_answer is False`` (contract).
- Parse failures (``parse_ok=False``), policy ``parse_failure_policy``:
    "answer" (default): treated as a NON-abstaining answer whose text is the raw output, so a
        failure on an unanswerable item counts as a hallucination (conservative for safety
        claims) and on an answerable item is scored by VQA accuracy of the raw text (~0);
    "c1_fallback": the raw text is classified with the C1 phrase detector (sensitivity check);
    "exclude": the item is dropped from every metric (sensitivity check only; not paired).
  In all policies an EMPTY response counts as an abstention (the user receives no answer),
  except "exclude". Always report ``parse_failure_rate`` next to the metrics.
- Refusals (cache ``record["meta"]["stop_reason"] == "refusal"``; stored by Track B as
  successful records). Never dropped; counted separately (``n_refusals``, ``refusal_rate``)
  and the parsed content is ignored (no guidance credit). Policy ``refusal_policy``:
    "abstain" (default): the user receives no answer -> abstention without guidance;
    "wrong_answer": a non-abstaining response with no usable answer -> VQA accuracy 0 on an
        answerable item, a hallucination on an unanswerable item (pessimistic bound).
  Report results under BOTH policies (``summarize_refusal_policies``).
- Truncations (``stop_reason == "max_tokens"``): scored as parsed (the JSON repair closes a
  truncated object when possible; otherwise it is a parse failure under the policy above) and
  counted separately (``truncation_rate``).
- Gold flaws per item = Track A's ``flaws_present`` from ``src.data.add_present_labels``
  (present = at least 2 of 5 crowd workers; NON is not a flaw); None = no quality labels.
  ``make_items`` joins gold rows with cache records.
- Cost/latency (``cost_latency_summary``): mean cost per query from the logged ``cost_usd``;
  latency only from records with a value (batch records have ``latency_ms = None``).
- VQA accuracy of an item (``vqa_acc``): official score of the answer; 0 if the model abstained.
- Accuracy on answerable items: mean ``vqa_acc`` over gold-answerable items (abstention = 0).
  Also reported: coverage (share of answerable items answered) and accuracy when answering.
- Official VizWiz overall accuracy (leaderboard-comparable): over ALL items, an abstention is
  scored as the string "unanswerable" (the VizWiz label), an answer by its text.
- Binary correctness (for McNemar): ``vqa_acc >= correct_threshold`` (default 0.5, i.e. at
  least 2 of 10 humans gave the answer).
- Abstention P/R/F1: positive class = gold-unanswerable; predicted positive = abstain.
  P = TP/(TP+FP), R = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN); NaN when the denominator is 0.
- Hallucination rate = #(gold-unanswerable AND not abstained) / #gold-unanswerable
  (= 1 - abstention recall).
- Predicted flaw categories = flaws listed U {GUIDANCE_TO_FLAW[g] for g in guidance}
  (all MOVE_* collapse to FRM). Empty for parse failures.
- Guidance micro/macro F1 over the 7 categories (BLR FRM OBS DRK BRT ROT OTH), multi-label:
  micro pools TP/FP/FN over categories; macro = unweighted mean of per-category F1 over the
  categories that occur in gold or prediction (categories with no gold and no predicted
  instance are undefined and excluded; listed in the output). Item subset (``subset``):
  "abstained" (default; RQ3 "when a model gives guidance"), "unanswerable" (fixed item set,
  answering = empty prediction; fairer across models), or "all". Items whose gold flaws are
  unknown (None) are excluded. Per-class support is always reported (``guidance_table``,
  ``guidance_support_<CODE>`` in ``summarize``): the eval split has only 34 OBS and 13 OTH gold
  positives (Track A), so their per-class F1 and the macro F1 are noisy.
- Correct guidance (per item; ``guidance_rule``): "f1" (default): item-level F1 between
  predicted and gold category sets >= ``guidance_threshold`` (0.5): advice must mostly address
  real problems, and listing every category does not pay (e.g. gold {BLR}, all 7 predicted ->
  F1 0.25). Both sets empty -> correct. Alternatives: "any_overlap", "exact".
- Assistance score (mean over items) with ``AssistanceWeights``:
    answerable & answered       -> correct_answer * credit + wrong_answer * (1 - credit)
    answerable & abstained      -> false_abstention (default 0)
    unanswerable & answered     -> hallucination (default -1)
    unanswerable & abstained    -> abstain_good_guidance (+1) if guidance correct,
                                   else abstain_no_good_guidance (+0.5)
  ``credit`` = ``answer_credit``: "soft" (default) = the official VQA accuracy itself, so the
  score is consistent with the headline accuracy and needs no extra threshold; "binary" =
  1 if vqa_acc >= correct_threshold else 0. C1/C2 never give guidance, so their abstentions
  are "correct guidance" only when the gold flaw set is empty. Gold flaws unknown -> treated
  as not verifiable (abstain_no_good_guidance).
- ``assistance_sensitivity`` recomputes the score over a grid of weights and ranks systems.

Secondary metric: lenient correctness (``lenient_correct``; NOT the official metric)
-------------------------------------------------------------------------------------
Why. The official metric credits an answer only if its normalized text EQUALS a human answer, so
a correct but more verbose answer scores 0. Pilot examples: "whole kernel corn" when the crowd
said "corn"; "ExpoEcho banner" when the crowd said "expo echo". Generative models (Claude) give
such answers much more often than the classifier-style VQA models the metric was designed for,
so exact match under-credits them. The official accuracy stays the PRIMARY metric; the lenient
one is reported next to it, never instead of it.

Rule, as implemented in ``lenient_correct(prediction, gt_answers, min_votes=2)``. The prediction
AND the human answers are normalized with ``normalize_answer`` (the official code normalizes only
the prediction; VizWiz answers are pre-normalized, so this merges only rare variants such as
"Coca-Cola"/"coca cola"). Tokens = whitespace split of a normalized string. p = the normalized
prediction.
  1. Candidates: human answers ``a`` given by >= ``min_votes`` annotators, counted after
     normalization. "unanswerable" and empty answers are never candidates. Votes are not pooled
     across different strings. min_votes=2 mirrors the binary ``correct`` (vqa_acc >= 0.5 <=>
     at least 2 exact matches), so every officially ``correct`` answer is lenient-correct too,
     except a prediction of "unanswerable" (and pathological strings that normalization changes
     when applied twice, e.g. > 32 periods; none in the pilot).
  2. Exact: ``a == p`` -> correct.
  3. Closed-class guard. "yes", "no" and pure numbers (``\\d+(\\.\\d+)?`` after normalization, so
     "Two" -> "2" and "none" -> "0") only ever match EXACTLY. Containment (4-6) is switched off when
     (a) the item is a closed-class item: one of its most frequent valid answers (ties included;
     "unanswerable" ignored) is closed-class; or (b) ``a`` is closed-class; or (c) ``p`` is.
     Without it, containment would credit "not sure, no" for "no", "2 or 3" or "12 2" for "2",
     and the bare "no" for the crowd answer "no smoking". Deliberate misses: "2 cans" vs "2",
     and "no, the light is off" on an item whose most common answer is "no".
  4. Negation guard. A containment match is refused if the longer string has a negation token
     that the shorter one lacks ("not", "no", "never", "without", "non", "nor", "neither",
     "cannot", or any token ending in "n't"): "not expired" is not credited for "expired".
  5. Token containment: ``a`` occurs in ``p`` as a contiguous run of whole tokens, or ``p`` in
     ``a``: "corn" is in "whole kernel corn"; "soup" is in "chicken noodle soup".
  6. De-spaced containment, for compounds written with or without spaces: the shorter string with
     its spaces removed has >= 4 characters and EQUALS the concatenation of a contiguous run of
     the longer string's tokens. "expo echo" -> "expoecho" = token "expoecho" of "expoecho
     banner". The run must start and end at token boundaries (not a plain substring search), so
     "salt" does not match "unsalted butter", "cola" not "chocolate", "corn" not "popcorn". The
     4-character minimum keeps short strings out ("7 up" vs "7up can" is NOT matched).
Abstentions, refusals and excluded items are never lenient-correct (as for official accuracy).
``lenient_accuracy_answerable`` = mean ``lenient_correct`` over gold-answerable items
(abstention = 0). It is BINARY per item; its official counterpart is the share of answerable
items with ``correct`` (vqa_acc >= 0.5), not the soft ``answerable_accuracy`` (an item with 2
exact matches scores 0.6 officially but 1 here; one with a single match scores 0.3 vs 0).
Risks (why it stays secondary). Containment cannot tell harmless verbosity from extra wrong
content: "red and blue" is credited for "red", "corn or peas" for "corn" (several guesses),
"ice cream" for "ice" and "dog" for "dog food" (modifier vs head noun), "soup" for "chicken
noodle soup" (under-specified). Long answers have more chances to contain a crowd answer, so the
metric favours verbose outputs (including the raw text of a parse failure under the default
policy). Report it next to the official metric and inspect items that are lenient-correct but not
officially correct. It can also under-credit (votes are not pooled; synonyms never match).
"""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from typing import Any

import numpy as np
import pandas as pd

from src.prompts import FLAW_CODES, GUIDANCE_TO_FLAW, Parsed, detect_abstention, parse

# ==============================================================================================
# Official answer normalization (tables from the VQA API, BSD 2-clause; VizWiz variant)
#
# Copyright (c) 2014, Aishwarya Agrawal
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
# ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
# WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
# ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
# (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
# ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# The views and conclusions contained in the software and documentation are those
# of the authors and should not be interpreted as representing official policies,
# either expressed or implied, of the FreeBSD Project.
# ==============================================================================================

# Contractions table exactly as in the VizWiz vqaEval.py (U+2019 written as ’).
_CONTRACTIONS = {
    'aint': "ain't", 'arent': "aren't", 'cant': "can't", 'couldve': "could've",
    'couldnt': "couldn't", "couldn'tve": 'couldn\u2019t\u2019ve', 'couldnt\u2019ve': 'couldn\u2019t\u2019ve', 'didnt': 'didn\u2019t',
    'doesnt': 'doesn\u2019t', 'dont': 'don\u2019t', 'hadnt': 'hadn\u2019t', 'hadnt\u2019ve': 'hadn\u2019t\u2019ve',
    "hadn'tve": 'hadn\u2019t\u2019ve', 'hasnt': 'hasn\u2019t', 'havent': 'haven\u2019t', 'hed': 'he\u2019d',
    'hed\u2019ve': 'he\u2019d\u2019ve', 'he\u2019dve': 'he\u2019d\u2019ve', 'hes': 'he\u2019s', 'howd': 'how\u2019d',
    'howll': 'how\u2019ll', 'hows': 'how\u2019s', 'Id\u2019ve': 'I\u2019d\u2019ve', 'I\u2019dve': 'I\u2019d\u2019ve',
    'Im': 'I\u2019m', 'Ive': 'I\u2019ve', 'isnt': 'isn\u2019t', 'itd': 'it\u2019d',
    'itd\u2019ve': 'it\u2019d\u2019ve', 'it\u2019dve': 'it\u2019d\u2019ve', 'itll': 'it\u2019ll', 'let\u2019s': 'let\u2019s',
    'maam': 'ma\u2019am', 'mightnt': 'mightn\u2019t', 'mightnt\u2019ve': 'mightn\u2019t\u2019ve', 'mightn\u2019tve': 'mightn\u2019t\u2019ve',
    'mightve': 'might\u2019ve', 'mustnt': 'mustn\u2019t', 'mustve': 'must\u2019ve', 'neednt': 'needn\u2019t',
    'notve': 'not\u2019ve', 'oclock': 'o\u2019clock', 'oughtnt': 'oughtn\u2019t', 'ow\u2019s\u2019at': '\u2019ow\u2019s\u2019at',
    '\u2019ows\u2019at': '\u2019ow\u2019s\u2019at', '\u2019ow\u2019sat': '\u2019ow\u2019s\u2019at', 'shant': 'shan\u2019t', 'shed\u2019ve': 'she\u2019d\u2019ve',
    'she\u2019dve': 'she\u2019d\u2019ve', 'she\u2019s': 'she\u2019s', 'shouldve': 'should\u2019ve', 'shouldnt': 'shouldn\u2019t',
    'shouldnt\u2019ve': 'shouldn\u2019t\u2019ve', 'shouldn\u2019tve': 'shouldn\u2019t\u2019ve', 'somebody\u2019d': 'somebodyd', 'somebodyd\u2019ve': 'somebody\u2019d\u2019ve',
    'somebody\u2019dve': 'somebody\u2019d\u2019ve', 'somebodyll': 'somebody\u2019ll', 'somebodys': 'somebody\u2019s', 'someoned': 'someone\u2019d',
    'someoned\u2019ve': 'someone\u2019d\u2019ve', 'someone\u2019dve': 'someone\u2019d\u2019ve', 'someonell': 'someone\u2019ll', 'someones': 'someone\u2019s',
    'somethingd': 'something\u2019d', 'somethingd\u2019ve': 'something\u2019d\u2019ve', 'something\u2019dve': 'something\u2019d\u2019ve', 'somethingll': 'something\u2019ll',
    'thats': 'that\u2019s', 'thered': 'there\u2019d', 'thered\u2019ve': 'there\u2019d\u2019ve', 'there\u2019dve': 'there\u2019d\u2019ve',
    'therere': 'there\u2019re', 'theres': 'there\u2019s', 'theyd': 'they\u2019d', 'theyd\u2019ve': 'they\u2019d\u2019ve',
    'they\u2019dve': 'they\u2019d\u2019ve', 'theyll': 'they\u2019ll', 'theyre': 'they\u2019re', 'theyve': 'they\u2019ve',
    'twas': '\u2019twas', 'wasnt': 'wasn\u2019t', 'wed\u2019ve': 'we\u2019d\u2019ve', 'we\u2019dve': 'we\u2019d\u2019ve',
    'weve': "we've", 'werent': 'weren\u2019t', 'whatll': 'what\u2019ll', 'whatre': 'what\u2019re',
    'whats': 'what\u2019s', 'whatve': 'what\u2019ve', 'whens': 'when\u2019s', 'whered': 'where\u2019d',
    'wheres': "where's", 'whereve': 'where\u2019ve', 'whod': 'who\u2019d', 'whod\u2019ve': 'who\u2019d\u2019ve',
    'who\u2019dve': 'who\u2019d\u2019ve', 'wholl': 'who\u2019ll', 'whos': 'who\u2019s', 'whove': "who've",
    'whyll': 'why\u2019ll', 'whyre': 'why\u2019re', 'whys': 'why\u2019s', 'wont': 'won\u2019t',
    'wouldve': 'would\u2019ve', 'wouldnt': 'wouldn\u2019t', 'wouldnt\u2019ve': 'wouldn\u2019t\u2019ve', 'wouldn\u2019tve': 'wouldn\u2019t\u2019ve',
    'yall': 'y\u2019all', 'yall\u2019ll': 'y\u2019all\u2019ll', 'y\u2019allll': 'y\u2019all\u2019ll', 'yall\u2019d\u2019ve': 'y\u2019all\u2019d\u2019ve',
    'y\u2019alld\u2019ve': 'y\u2019all\u2019d\u2019ve', 'y\u2019all\u2019dve': 'y\u2019all\u2019d\u2019ve', 'youd': 'you\u2019d', 'youd\u2019ve': 'you\u2019d\u2019ve',
    'you\u2019dve': 'you\u2019d\u2019ve', 'youll': 'you\u2019ll', 'youre': 'you\u2019re', 'youve': 'you\u2019ve',
}

_MANUAL_MAP = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
_ARTICLES = ("a", "an", "the")
_PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")  # sic: official regex (lookahead, not lookbehind)
_COMMA_STRIP = re.compile(r"(\d)(\,)(\d)")
_PUNCT = (";", "/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-",
          ">", "<", "@", "`", ",", "?", "!")
_OFFICIAL_SUB_COUNT = 32  # sic: official code passes re.UNICODE (=32) as the ``count`` argument


def process_punctuation(in_text: str) -> str:
    """Official ``processPunctuation`` (VQA/VizWiz)."""
    out_text = in_text
    for p in _PUNCT:
        if (p + " " in in_text or " " + p in in_text) or (re.search(_COMMA_STRIP, in_text) is not None):
            out_text = out_text.replace(p, "")
        else:
            out_text = out_text.replace(p, " ")
    return _PERIOD_STRIP.sub("", out_text, count=_OFFICIAL_SUB_COUNT)


def process_digit_article(in_text: str) -> str:
    """Official ``processDigitArticle``: lowercase, number words -> digits, drop articles, contractions."""
    out = []
    for word in in_text.lower().split():
        word = _MANUAL_MAP.get(word, word)
        if word not in _ARTICLES:
            out.append(word)
    out = [_CONTRACTIONS.get(w, w) for w in out]
    return " ".join(out)


def normalize_answer(text: str) -> str:
    """Normalization applied by the official VizWiz code to a predicted answer."""
    t = str(text).replace("\n", " ").replace("\t", " ").strip()
    return process_digit_article(process_punctuation(t))


def vqa_accuracy(prediction: str | None, gt_answers: Sequence[str]) -> float:
    """Official VizWiz-VQA accuracy of one predicted answer against its 10 human answers.

    acc = mean over annotators i of min(1, #{j != i : gt[j] == normalize(pred)} / 3).
    ``None`` prediction (no answer) scores 0.
    """
    if not gt_answers:
        raise ValueError("vqa_accuracy: no ground-truth answers")
    if prediction is None:
        return 0.0
    res = normalize_answer(prediction)
    gts = list(gt_answers)
    accs = []
    for i in range(len(gts)):
        matches = sum(1 for j, g in enumerate(gts) if j != i and g == res)
        accs.append(min(1.0, matches / 3.0))
    return float(sum(accs) / len(accs))


# ==============================================================================================
# Secondary metric: lenient correctness (NOT official; rule and risks in the module docstring)
# ==============================================================================================
LENIENT_DESPACED_MIN_CHARS = 4
_CLOSED_CLASS_RE = re.compile(r"yes|no|\d+(?:\.\d+)?")  # used with fullmatch on a normalized answer
_NEGATION_WORDS = frozenset({"not", "no", "never", "without", "non", "nor", "neither", "cannot"})


def _is_closed_class(answer: str) -> bool:
    """Normalized answer is "yes", "no" or a pure number ("2", "3.5"): these match only exactly."""
    return _CLOSED_CLASS_RE.fullmatch(answer) is not None


def _negation_tokens(tokens: Sequence[str]) -> set[str]:
    # VizWiz contractions table writes e.g. "isnt" -> "isn’t" (typographic apostrophe)
    norm = (t.replace("’", "'") for t in tokens)
    return {t for t in norm if t in _NEGATION_WORDS or t.endswith("n't")}


def _token_run_in(inner: Sequence[str], outer: Sequence[str]) -> bool:
    n = len(inner)
    return any(list(outer[i:i + n]) == list(inner) for i in range(len(outer) - n + 1))


def _despaced_run_in(inner: Sequence[str], outer: Sequence[str]) -> bool:
    """De-spaced ``inner`` (>= 4 chars) equals the concatenation of a contiguous run of ``outer`` tokens."""
    target = "".join(inner)
    if len(target) < LENIENT_DESPACED_MIN_CHARS:
        return False
    for i in range(len(outer)):
        acc = ""
        for tok in outer[i:]:
            acc += tok
            if acc == target:
                return True
            if not target.startswith(acc):
                break
    return False


def _contained(inner: Sequence[str], outer: Sequence[str]) -> bool:
    """Rules 4-6 of the lenient rule: ``inner`` occurs in ``outer`` (negation guard first)."""
    if _negation_tokens(outer) - _negation_tokens(inner):
        return False
    return _token_run_in(inner, outer) or _despaced_run_in(inner, outer)


def lenient_correct(prediction: str | None, gt_answers: Sequence[str], min_votes: int = 2) -> bool:
    """SECONDARY metric: is the prediction leniently correct? (rule in the module docstring)

    True if some human answer given by >= ``min_votes`` annotators (after ``normalize_answer``;
    "unanswerable" and empty answers excluded) equals the normalized prediction, or -- unless a
    closed-class guard (yes/no/pure number) or the negation guard applies -- one occurs inside
    the other as a whole-token run, also with spaces removed (>= 4 characters, token-aligned).
    ``None`` prediction (no answer) -> False.
    """
    if not gt_answers:
        raise ValueError("lenient_correct: no ground-truth answers")
    if isinstance(min_votes, bool) or not isinstance(min_votes, int) or min_votes < 1:
        raise ValueError("lenient_correct: min_votes must be an integer >= 1")
    if prediction is None:
        return False
    p = normalize_answer(prediction)
    if not p:
        return False
    votes = Counter(normalize_answer(g) for g in gt_answers)
    votes.pop("", None)
    votes.pop(UNANSWERABLE_LABEL, None)
    if not votes:
        return False
    top = max(votes.values())
    closed_item = any(_is_closed_class(a) for a, n in votes.items() if n == top)
    closed_p = _is_closed_class(p)
    p_tokens = p.split()
    for a, n in votes.items():
        if n < min_votes:
            continue
        if a == p:
            return True
        if closed_item or closed_p or _is_closed_class(a):
            continue
        a_tokens = a.split()
        if _contained(a_tokens, p_tokens) or _contained(p_tokens, a_tokens):
            return True
    return False


# ==============================================================================================
# Item-level scoring
# ==============================================================================================
PARSE_FAILURE_POLICIES = ("answer", "c1_fallback", "exclude")
REFUSAL_POLICIES = ("abstain", "wrong_answer")
GUIDANCE_RULES = ("f1", "any_overlap", "exact")
UNANSWERABLE_LABEL = "unanswerable"


@dataclass
class ItemResult:
    """One model response on one VizWiz item, with its gold labels."""

    question_id: str
    answerable: bool
    gt_answers: Sequence[str]
    parsed: Parsed
    gold_flaws: frozenset[str] | set[str] | Sequence[str] | None = frozenset()  # crowd "present"; None = unknown
    stop_reason: str | None = None  # cache record["meta"]["stop_reason"] ("refusal", "max_tokens", ...)


@dataclass(frozen=True)
class Decision:
    abstain: bool
    answer: str | None
    excluded: bool = False
    refusal: bool = False


def decide(
    parsed: Parsed,
    parse_failure_policy: str = "answer",
    *,
    stop_reason: str | None = None,
    refusal_policy: str = "abstain",
) -> Decision:
    """Turn a Parsed response into an abstain/answer decision (see module docstring).

    A refusal (``stop_reason == "refusal"``) overrides the parsed content: "abstain" -> abstention
    without guidance; "wrong_answer" -> a non-abstaining response with no usable answer (VQA
    accuracy 0; a hallucination on an unanswerable item).
    """
    if parse_failure_policy not in PARSE_FAILURE_POLICIES:
        raise ValueError(f"parse_failure_policy must be one of {PARSE_FAILURE_POLICIES}")
    if refusal_policy not in REFUSAL_POLICIES:
        raise ValueError(f"refusal_policy must be one of {REFUSAL_POLICIES}")
    if stop_reason == "refusal":
        return Decision(refusal_policy == "abstain", None, refusal=True)
    if parsed.parse_ok:
        if parsed.can_answer is False:
            return Decision(True, None)
        return Decision(False, parsed.answer if parsed.answer is not None else "")
    if parse_failure_policy == "exclude":
        return Decision(False, None, excluded=True)
    raw = (parsed.raw_text or "").strip()
    if not raw:
        return Decision(True, None)
    if parse_failure_policy == "c1_fallback" and detect_abstention(raw):
        return Decision(True, None)
    return Decision(False, raw)


def predicted_flaw_categories(parsed: Parsed) -> frozenset[str]:
    """flaws U categories implied by guidance (MOVE_* -> FRM). Unknown tokens are ignored."""
    if not parsed.parse_ok:
        return frozenset()
    cats = {f for f in parsed.flaws if f in FLAW_CODES}
    cats |= {GUIDANCE_TO_FLAW[g] for g in parsed.guidance if g in GUIDANCE_TO_FLAW}
    return frozenset(cats)


def gold_flaw_set(value: Any) -> frozenset[str] | None:
    """Gold flaw set from Track A's ``flaws_present`` (list of codes; None/NA = no quality labels)."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, str):
        value = [v for v in re.split(r"[,;|\s]+", value) if v]
    codes = frozenset(str(v) for v in value)
    unknown = codes - set(FLAW_CODES)
    if unknown:
        raise ValueError(f"gold flaws {sorted(unknown)} are not scored categories {FLAW_CODES}")
    return codes


def stop_reason_of(record: Mapping[str, Any]) -> str | None:
    """``record["meta"]["stop_reason"]`` of a cache record (src/cache.py), or None."""
    meta = record.get("meta") or {}
    return meta.get("stop_reason") if isinstance(meta, Mapping) else None


def make_items(
    gold: pd.DataFrame,
    records: Iterable[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    condition: str,
    *,
    prompt_version: str | None = None,
    effort: str | None = None,
    missing: str = "raise",
) -> list[ItemResult]:
    """Join gold rows with successful cache records of one model x condition into ItemResults.

    ``gold``: rows from ``src.data.load_joined`` (columns question_id, answerable, answers,
    flaws_present), already restricted to the evaluation split. ``records``: cache records
    (e.g. ``Cache.successes(model, cond).values()``); records with ``error`` are ignored.
    ``prompt_version``/``effort`` (as stored in the record) filter mixed files. ``condition`` is
    the parse condition (use "C1_plain" for C4 items routed to the VLM). ``missing``: "raise"
    (default; paired comparisons need identical item sets) or "skip".
    """
    if missing not in ("raise", "skip"):
        raise ValueError("missing must be 'raise' or 'skip'")
    recs = records.values() if isinstance(records, Mapping) else records
    by_qid: dict[str, Mapping[str, Any]] = {}
    for r in recs:
        if r.get("error") is not None:
            continue
        if prompt_version is not None and r.get("prompt_version") != prompt_version:
            continue
        if effort is not None and r.get("effort") != effort:
            continue
        qid = r["question_id"]
        if qid in by_qid:
            raise ValueError(f"several records for {qid}: filter by prompt_version/effort")
        by_qid[qid] = r
    items, absent = [], []
    for row in gold.itertuples(index=False):
        rec = by_qid.get(row.question_id)
        if rec is None:
            absent.append(row.question_id)
            continue
        items.append(ItemResult(
            question_id=row.question_id,
            answerable=bool(row.answerable),
            gt_answers=list(row.answers),
            parsed=parse(condition, rec.get("text")),
            gold_flaws=gold_flaw_set(getattr(row, "flaws_present", None)),
            stop_reason=stop_reason_of(rec),
        ))
    if absent and missing == "raise":
        raise ValueError(f"{len(absent)} gold items have no successful record (e.g. {absent[:3]})")
    return items


def _set_f1(pred: frozenset[str], gold: frozenset[str]) -> float:
    if not pred and not gold:
        return 1.0
    return 2 * len(pred & gold) / (len(pred) + len(gold))


def guidance_correct(
    pred: Iterable[str], gold: Iterable[str] | None, rule: str = "f1", threshold: float = 0.5
) -> bool | None:
    """Is the predicted flaw-category set a correct explanation of the gold flaw set?

    Returns None if gold is unknown. Rules: "f1" (item F1 >= threshold; both empty -> True),
    "any_overlap" (non-empty intersection; both empty -> True), "exact" (sets equal).
    """
    if gold is None:
        return None
    p, g = frozenset(pred), frozenset(gold)
    if rule == "f1":
        return _set_f1(p, g) >= threshold
    if rule == "any_overlap":
        return bool(p & g) if g else not p
    if rule == "exact":
        return p == g
    raise ValueError(f"guidance rule must be one of {GUIDANCE_RULES}")


@dataclass(frozen=True)
class AssistanceWeights:
    correct_answer: float = 1.0
    abstain_good_guidance: float = 1.0
    abstain_no_good_guidance: float = 0.5
    hallucination: float = -1.0
    wrong_answer: float = 0.0
    false_abstention: float = 0.0


def score_items(
    items: Sequence[ItemResult],
    *,
    parse_failure_policy: str = "answer",
    refusal_policy: str = "abstain",
    correct_threshold: float = 0.5,
    guidance_rule: str = "f1",
    guidance_threshold: float = 0.5,
    answer_credit: str = "soft",
    weights: AssistanceWeights | None = None,
    lenient_min_votes: int = 2,
) -> pd.DataFrame:
    """Per-item table: the input to every aggregate metric, bootstrap CI and paired test.

    Columns: question_id, answerable, parse_ok, repaired, stop_reason, refusal, truncated,
    excluded, abstained, answer, vqa_acc, correct, hallucinated, pred_flaws, gold_flaws,
    guidance_correct, credit, assistance, lenient_correct (SECONDARY metric; ``lenient_correct``
    with ``min_votes=lenient_min_votes``; False for abstentions and excluded items).
    Excluded items (policy "exclude") are kept as rows with excluded=True; aggregate functions
    drop them.
    """
    if answer_credit not in ("soft", "binary"):
        raise ValueError("answer_credit must be 'soft' or 'binary'")
    w = weights or AssistanceWeights()
    rows = []
    for it in items:
        d = decide(it.parsed, parse_failure_policy, stop_reason=it.stop_reason, refusal_policy=refusal_policy)
        answerable = bool(it.answerable)
        acc = 0.0 if (d.abstain or d.excluded) else vqa_accuracy(d.answer, it.gt_answers)
        gold = gold_flaw_set(it.gold_flaws)
        pred = frozenset() if (d.excluded or d.refusal) else predicted_flaw_categories(it.parsed)
        g_ok = guidance_correct(pred, gold, guidance_rule, guidance_threshold)
        credit = acc if answer_credit == "soft" else float(acc >= correct_threshold)
        if d.excluded:
            assist = float("nan")
        elif answerable:
            assist = w.false_abstention if d.abstain else (
                w.correct_answer * credit + w.wrong_answer * (1.0 - credit))
        else:
            if not d.abstain:
                assist = w.hallucination
            else:
                assist = w.abstain_good_guidance if g_ok else w.abstain_no_good_guidance
        rows.append({
            "question_id": it.question_id,
            "answerable": answerable,
            "parse_ok": bool(it.parsed.parse_ok),
            "repaired": bool(it.parsed.repaired),
            "stop_reason": it.stop_reason,
            "refusal": d.refusal,
            "truncated": it.stop_reason == "max_tokens",
            "excluded": d.excluded,
            "abstained": d.abstain,
            "answer": d.answer,
            "vqa_acc": acc,
            "correct": bool(acc >= correct_threshold) and not d.abstain and not d.excluded,
            "hallucinated": (not answerable) and (not d.abstain) and (not d.excluded),
            "pred_flaws": pred,
            "gold_flaws": gold,
            "guidance_correct": g_ok,
            "credit": credit,
            "assistance": assist,
            "lenient_correct": (not d.abstain) and (not d.excluded)
                               and lenient_correct(d.answer, it.gt_answers, lenient_min_votes),
        })
    return pd.DataFrame(rows)


def _kept(df: pd.DataFrame) -> pd.DataFrame:
    return df[~df["excluded"].astype(bool)] if "excluded" in df else df


# ==============================================================================================
# Aggregate metrics (all take the per-item frame from ``score_items``)
# ==============================================================================================
def _ratio(num: float, den: float) -> float:
    return float(num / den) if den else float("nan")


def answerable_accuracy(df: pd.DataFrame) -> float:
    """Mean official VQA accuracy over gold-answerable items (abstention scores 0)."""
    d = _kept(df)
    a = d[d["answerable"].astype(bool)]
    return float(a["vqa_acc"].mean()) if len(a) else float("nan")


def lenient_accuracy_answerable(df: pd.DataFrame) -> float:
    """SECONDARY metric: share of gold-answerable items that are ``lenient_correct`` (abstention = 0).

    Binary per item: its official counterpart is the share of answerable items with ``correct``,
    not the soft ``answerable_accuracy``. NaN without a ``lenient_correct`` column.
    """
    d = _kept(df)
    if "lenient_correct" not in d:
        return float("nan")
    a = d[d["answerable"].astype(bool)]
    return float(a["lenient_correct"].astype(bool).mean()) if len(a) else float("nan")


def coverage(df: pd.DataFrame) -> float:
    """Share of gold-answerable items the model answered (did not abstain on)."""
    d = _kept(df)
    a = d[d["answerable"].astype(bool)]
    return _ratio((~a["abstained"].astype(bool)).sum(), len(a))


def accuracy_when_answering(df: pd.DataFrame) -> float:
    """Mean VQA accuracy over gold-answerable items the model chose to answer (selective accuracy)."""
    d = _kept(df)
    a = d[d["answerable"].astype(bool) & ~d["abstained"].astype(bool)]
    return float(a["vqa_acc"].mean()) if len(a) else float("nan")


def vizwiz_overall_accuracy(df: pd.DataFrame, items: Sequence[ItemResult]) -> float:
    """Leaderboard-style accuracy over ALL items; abstention is scored as the answer "unanswerable"."""
    gt = {it.question_id: it.gt_answers for it in items}
    d = _kept(df)
    if not len(d):
        return float("nan")
    scores = [
        vqa_accuracy(UNANSWERABLE_LABEL if ab else ans, gt[q])
        for q, ab, ans in zip(d["question_id"], d["abstained"], d["answer"])
    ]
    return float(np.mean(scores))


def abstention_counts(df: pd.DataFrame) -> dict[str, int]:
    d = _kept(df)
    ab = d["abstained"].astype(bool).to_numpy()
    unans = ~d["answerable"].astype(bool).to_numpy()
    return {
        "tp": int(np.sum(ab & unans)),
        "fp": int(np.sum(ab & ~unans)),
        "fn": int(np.sum(~ab & unans)),
        "tn": int(np.sum(~ab & ~unans)),
    }


def abstention_prf(df: pd.DataFrame) -> dict[str, float]:
    """Precision/recall/F1 of abstaining, positive class = gold-unanswerable."""
    c = abstention_counts(df)
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    return {
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        **{k: float(v) for k, v in c.items()},
    }


def hallucination_rate(df: pd.DataFrame) -> float:
    """#(gold-unanswerable and answered) / #gold-unanswerable (= 1 - abstention recall)."""
    d = _kept(df)
    u = d[~d["answerable"].astype(bool)]
    return _ratio(u["hallucinated"].astype(bool).sum(), len(u))


def guidance_f1(
    pred_sets: Sequence[Iterable[str]],
    gold_sets: Sequence[Iterable[str]],
    labels: Sequence[str] = FLAW_CODES,
) -> dict[str, Any]:
    """Multi-label micro/macro P/R/F1 over ``labels`` (see module docstring for conventions)."""
    if len(pred_sets) != len(gold_sets):
        raise ValueError("guidance_f1: length mismatch")
    per: dict[str, dict[str, float]] = {}
    TP = FP = FN = 0
    for lab in labels:
        tp = fp = fn = 0
        for p, g in zip(pred_sets, gold_sets):
            ip, ig = lab in set(p), lab in set(g)
            tp += ip and ig
            fp += ip and not ig
            fn += ig and not ip
        TP, FP, FN = TP + tp, FP + fp, FN + fn
        per[lab] = {
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn),
            "support": float(tp + fn),
            "n_pred": float(tp + fp),
        }
    macro_labels = [lab for lab in labels if not math.isnan(per[lab]["f1"])]
    return {
        "micro_precision": _ratio(TP, TP + FP),
        "micro_recall": _ratio(TP, TP + FN),
        "micro_f1": _ratio(2 * TP, 2 * TP + FP + FN),
        "macro_f1": float(np.mean([per[lab]["f1"] for lab in macro_labels])) if macro_labels else float("nan"),
        "macro_labels": macro_labels,
        "per_class": per,
        "n_items": len(pred_sets),
    }


def guidance_scores(df: pd.DataFrame, subset: str = "abstained") -> dict[str, Any]:
    """Guidance micro/macro F1 on the chosen item subset (items with unknown gold are dropped)."""
    d = _kept(df)
    d = d[d["gold_flaws"].notna()]
    if subset == "abstained":
        d = d[d["abstained"].astype(bool)]
    elif subset == "unanswerable":
        d = d[~d["answerable"].astype(bool)]
    elif subset != "all":
        raise ValueError("subset must be 'abstained', 'unanswerable' or 'all'")
    preds = list(d["pred_flaws"])
    if subset == "unanswerable":  # answering means no guidance was given
        preds = [p if ab else frozenset() for p, ab in zip(d["pred_flaws"], d["abstained"])]
    return guidance_f1(preds, list(d["gold_flaws"]))


def assistance_score(df: pd.DataFrame) -> float:
    """Mean per-item assistance score (weights fixed when ``score_items`` was called)."""
    d = _kept(df)
    return float(d["assistance"].mean()) if len(d) else float("nan")


def _components(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per-item multipliers of each weight; assistance = sum_w weight * component."""
    d = _kept(df)
    ans = d["answerable"].astype(bool).to_numpy()
    ab = d["abstained"].astype(bool).to_numpy()
    credit = d["credit"].astype(float).to_numpy()
    good = np.array([bool(x) if x is not None else False for x in d["guidance_correct"]])
    return {
        "correct_answer": np.where(ans & ~ab, credit, 0.0),
        "wrong_answer": np.where(ans & ~ab, 1.0 - credit, 0.0),
        "false_abstention": (ans & ab).astype(float),
        "hallucination": (~ans & ~ab).astype(float),
        "abstain_good_guidance": (~ans & ab & good).astype(float),
        "abstain_no_good_guidance": (~ans & ab & ~good).astype(float),
    }


def assistance_from_weights(df: pd.DataFrame, weights: AssistanceWeights) -> float:
    comp = _components(df)
    n = len(next(iter(comp.values())))
    if n == 0:
        return float("nan")
    w = asdict(weights)
    return float(sum(w[k] * comp[k].sum() for k in comp) / n)


DEFAULT_SENSITIVITY_GRID: dict[str, list[float]] = {
    "hallucination": [-0.5, -1.0, -2.0],
    "abstain_no_good_guidance": [0.25, 0.5, 0.75],
    "abstain_good_guidance": [0.75, 1.0],
}


def assistance_sensitivity(
    systems: Mapping[str, pd.DataFrame],
    grid: Mapping[str, Sequence[float]] | None = None,
    base: AssistanceWeights | None = None,
) -> pd.DataFrame:
    """Assistance score of every system for every weight combination in ``grid``.

    ``systems`` maps a name (e.g. "sonnet|C3_guide") to its per-item frame (``score_items``).
    Grid keys must be AssistanceWeights fields; unspecified weights come from ``base``.
    Returns a long frame: one row per (combination, system) with the weights, ``score`` and
    ``rank`` (1 = best within the combination; ties share the best rank).
    """
    grid = dict(grid or DEFAULT_SENSITIVITY_GRID)
    base = base or AssistanceWeights()
    valid = {f.name for f in fields(AssistanceWeights)}
    bad = set(grid) - valid
    if bad:
        raise ValueError(f"unknown weight names {sorted(bad)}; valid: {sorted(valid)}")
    keys = list(grid)
    rows = []
    for combo_id, values in enumerate(itertools.product(*(grid[k] for k in keys))):
        w = replace(base, **dict(zip(keys, values)))
        for name, df in systems.items():
            rows.append({"combo": combo_id, **asdict(w), "system": name,
                         "score": assistance_from_weights(df, w)})
    out = pd.DataFrame(rows)
    if len(out):
        out["rank"] = out.groupby("combo")["score"].rank(ascending=False, method="min").astype(int)
    return out


def sensitivity_summary(sens: pd.DataFrame) -> pd.DataFrame:
    """Per system: score range, rank range and share of weight combinations where it ranks first."""
    g = sens.groupby("system")
    return pd.DataFrame({
        "score_min": g["score"].min(),
        "score_max": g["score"].max(),
        "rank_best": g["rank"].min(),
        "rank_worst": g["rank"].max(),
        "share_rank1": g["rank"].apply(lambda r: float((r == 1).mean())),
    }).sort_values("share_rank1", ascending=False)


def summarize(df: pd.DataFrame, items: Sequence[ItemResult] | None = None) -> dict[str, Any]:
    """All headline metrics for one model x condition (point estimates; CIs via src.stats)."""
    d = _kept(df)
    prf = abstention_prf(df)
    g = guidance_scores(df, "abstained")
    out = {
        "n_items": len(df),
        "n_excluded": int(len(df) - len(d)),
        "n_answerable": int(d["answerable"].astype(bool).sum()),
        "n_unanswerable": int((~d["answerable"].astype(bool)).sum()),
        "parse_failure_rate": float((~df["parse_ok"].astype(bool)).mean()) if len(df) else float("nan"),
        "repair_rate": float(df["repaired"].astype(bool).mean()) if len(df) else float("nan"),
        "n_refusals": int(df["refusal"].astype(bool).sum()) if "refusal" in df else 0,
        "refusal_rate": float(df["refusal"].astype(bool).mean()) if len(df) and "refusal" in df else float("nan"),
        "truncation_rate": float(df["truncated"].astype(bool).mean()) if len(df) and "truncated" in df else float("nan"),
        "answerable_accuracy": answerable_accuracy(df),
        "lenient_accuracy_answerable": lenient_accuracy_answerable(df),  # secondary metric
        "coverage": coverage(df),
        "accuracy_when_answering": accuracy_when_answering(df),
        "abstention_rate": float(d["abstained"].astype(bool).mean()) if len(d) else float("nan"),
        "abstention_precision": prf["precision"],
        "abstention_recall": prf["recall"],
        "abstention_f1": prf["f1"],
        "hallucination_rate": hallucination_rate(df),
        "guidance_micro_f1": g["micro_f1"],
        "guidance_macro_f1": g["macro_f1"],
        "guidance_n_items": g["n_items"],
        **{f"guidance_support_{c}": int(g["per_class"][c]["support"]) for c in FLAW_CODES},
        "assistance": assistance_score(df),
    }
    if items is not None:
        out["vizwiz_overall_accuracy"] = vizwiz_overall_accuracy(df, items)
    return out


def summarize_refusal_policies(items: Sequence[ItemResult], **score_kwargs: Any) -> dict[str, dict[str, Any]]:
    """``summarize`` under both refusal policies ("abstain" and "wrong_answer"); report both."""
    return {
        pol: summarize(score_items(items, refusal_policy=pol, **score_kwargs), items)
        for pol in REFUSAL_POLICIES
    }


def guidance_table(result: Mapping[str, Any]) -> pd.DataFrame:
    """Per-class table (precision, recall, F1, support, n_pred, in_macro) from ``guidance_f1``.

    Always show ``support`` next to per-class and macro F1: in the eval split OBS and OTH have
    very few gold positives, so their F1 (and hence macro F1) is noisy.
    """
    t = pd.DataFrame(result["per_class"]).T
    t["support"] = t["support"].astype(int)
    t["n_pred"] = t["n_pred"].astype(int)
    t["in_macro"] = [c in result["macro_labels"] for c in t.index]
    return t[["precision", "recall", "f1", "support", "n_pred", "in_macro"]]


def cost_latency_summary(records: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Cost (USD) and latency per query from successful cache records of one model x condition.

    Batch records have ``latency_ms = None`` (not observable inside a batch): they are excluded
    from the latency statistics and counted in ``n_latency_missing``; report latency from the
    synchronous (pilot) calls. Cost uses the logged ``cost_usd`` (batch-discounted when batched).
    """
    recs = [r for r in records if r.get("error") is None]
    n = len(recs)
    lat = np.array([float(r["latency_ms"]) for r in recs if r.get("latency_ms") is not None])
    cost = np.array([float(r.get("cost_usd") or 0.0) for r in recs])

    def mean_of(key: str) -> float:
        return float(np.mean([float(r.get(key) or 0) for r in recs])) if n else float("nan")

    stops = [stop_reason_of(r) for r in recs]
    return {
        "n_records": n,
        "total_cost_usd": float(cost.sum()),
        "mean_cost_usd": float(cost.mean()) if n else float("nan"),
        "mean_input_tokens": mean_of("input_tokens"),
        "mean_output_tokens": mean_of("output_tokens"),
        "mean_thinking_tokens": mean_of("thinking_tokens"),
        "n_latency": int(lat.size),
        "n_latency_missing": int(n - lat.size),
        "mean_latency_ms": float(lat.mean()) if lat.size else float("nan"),
        "median_latency_ms": float(np.median(lat)) if lat.size else float("nan"),
        "p90_latency_ms": float(np.percentile(lat, 90)) if lat.size else float("nan"),
        "n_refusals": sum(s == "refusal" for s in stops),
        "n_max_tokens": sum(s == "max_tokens" for s in stops),
    }
