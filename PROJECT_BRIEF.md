# Answer or Guide? — Project Brief

**Title:** Answer or Guide? Evaluating vision–language assistants on photos taken by blind people, and teaching them to explain how to retake the photo.

**Context**
- Photos taken by blind people are often blurred, poorly framed, too dark or too bright, or obstructed by a finger. VizWiz-VQA (Gurari et al., CVPR 2018) collects real images and spoken questions from blind users, and many of the questions cannot be answered from the image.
- Chiu et al. (CVPR 2020, VizWiz-QualityIssues) showed that unanswerability is strongly linked to unrecognizable images, and proposed predicting *why* a question is unanswerable.
- Huh et al. (COLM 2024, VizWiz-LF) found that VLM long-form answers often hallucinate on unanswerable questions, and evaluated abstention prompting.
- **Gap:** blind users need more than "I can't answer". They need **actionable instructions to retake the photo** ("hold steady", "move back", "remove your finger", "add light"). Today's small, **on-device** VLMs (which matter for privacy) are rarely evaluated on this.

**Research questions**
- **RQ1:** How do current VLMs perform on answerable vs unanswerable VizWiz questions, along a size ladder within one family (Claude Haiku 5.5 → Sonnet 5.5 → Opus 5.5 → Fable 5.2) plus one small open-weight model from another family that could run on a phone? How often do they answer confidently when the question is unanswerable (hallucination rate)? Does a bigger model hallucinate less?
- **RQ2:** Do prompting strategies (Plain, Abstain, Guide) reduce hallucination without hurting accuracy on answerable questions?
- **RQ3:** When a model gives guidance, does it match the crowd-labelled quality flaws?
- **RQ4:** Does a cheap quality-flaw router (frozen image embeddings + linear probe trained on VizWiz-QualityIssues) improve the trade-off between accuracy, abstention, guidance and cost?
- **RQ5 (cheap ablation):** Does more reasoning effort reduce hallucination? Same model (Claude Sonnet 5.5), effort `low` vs `high`, on 200 items.

**Guidance vocabulary (controlled)** and mapping to VizWiz quality flaws:

| Flaw | Guidance |
|---|---|
| BLR (blur) | HOLD_STEADY |
| FRM (framing) | MOVE_BACK / MOVE_CLOSER / MOVE_LEFT / MOVE_RIGHT / MOVE_UP / MOVE_DOWN (scored at the category level FRAMING) |
| OBS (obstruction) | REMOVE_OBSTRUCTION |
| DRK (too dark) | MORE_LIGHT |
| BRT (too bright) | REDUCE_GLARE |
| ROT (rotation) | ROTATE_CAMERA |
| OTH (other) | OTHER |

**Conditions**
- **C1 Plain:** answer the question.
- **C2 Abstain:** answer, or say it cannot be answered.
- **C3 Guide:** answer, or abstain with flaw reasons and 1–2 guidance actions from the vocabulary.
- **C4 Router:** the probe predicts unrecognizable/flaws; above a threshold τ it returns template guidance, otherwise it calls the VLM with C1.

**Metrics**
- Accuracy on answerable questions, with the official VizWiz/VQA accuracy (min(#matching human answers / 3, 1), averaged over annotator subsets).
- Abstention precision, recall and F1 on unanswerable questions.
- Hallucination rate: a non-abstaining answer on a gold-unanswerable item.
- Guidance correctness: micro and macro F1 of the predicted flaw categories against crowd flaws (use the dataset's own definition of a "present" flaw; document the threshold).
- Cost (USD) and latency per query.
- Secondary "assistance score" with sensitivity analysis on the weights: +1 correct answer, +1 correct abstention with correct guidance, +0.5 correct abstention without correct guidance, −1 hallucination.

**Ethics:** VizWiz images come from blind users and may contain private information. Do not redistribute images (keep `data/` in `.gitignore`). In the paper, only show examples after visually checking that they contain no personal data, or blur them. Follow the dataset license.
