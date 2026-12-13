# Related work notes (Track E, prepared for Sprint 5)

Status: 2026-12-13. Every paper below is in `paper/references.bib` with the source it was checked against.
The only `[VERIFY]` entry is `holm1979simple` (JSTOR blocks automated access; see its bib comment).
"Tier" marks what I recommend to cite in the 4–6 page paper (CORE) versus what is verified but optional.
Facts and numbers quoted below come from the papers' abstracts or full text as read on 2026-12-13. Nothing is
paraphrased from memory.

RQ shorthand (from `PROJECT_BRIEF.md`): **RQ1** answerable vs. unanswerable performance and hallucination along a
model-size ladder plus a small on-device model; **RQ2** Plain / Abstain / Guide prompting; **RQ3** whether guidance
matches the crowd flaws; **RQ4** cheap quality-flaw router; **RQ5** reasoning effort vs. hallucination.

---

## 0. Discrepancies between the brief and the sources

| Brief says | What the sources say | Action |
|---|---|---|
| Huh et al., **COLM 2025** (VizWiz-LF) | **COLM 2024** (First Conference on Language Modeling), oral spotlight. OpenReview `z7FvXbyyrM`, venueid `colmweb.org/COLM/2024/Conference`; arXiv:2408.06303 | Write "COLM 2024" in the paper. Key: `huh2024vizwizlf`. Fix the brief/README if they repeat it. |
| Gurari et al., CVPR 2018 | Correct. 8 authors, pp. 3608–3617 | none |
| Chiu et al., CVPR 2020, "predict *why* a question is unanswerable" | Correct. One of their four contributions is deciding whether a question is unanswerable because the content is **unrecognizable** or because the content of interest is **missing from the field of view** | Phrase it that way. |
| "VQA v2 paper if the metric definition lives there" | Not needed. Antol et al. (ICCV 2015) define `min(#humans/3, 1)` and, in footnote 2, the averaging over all 10-choose-9 annotator subsets | Cite `antol2015vqa` for the metric. |
| "Today's small, on-device VLMs are **rarely evaluated** on this" | Partly weakened: there is now a small on-device VLM built and evaluated for BLV users (`choudhary2026smolvlblv`, EMNLP 2026). It targets navigation/scene description, not unanswerability or retake guidance | Narrow the claim (see "Gap we fill"). |
| Gap: "users need actionable instructions to retake the photo" | Prior work already generates retake/reframing guidance with VLMs (`liu2024rightthisway`, NeurIPS 2024; `yang2024viassist`) and with non-VLM flaw classifiers (`ohata2022pinf`) | Do **not** claim to be the first to generate retake guidance with VLMs. See "Gap we fill". |

Two smaller notes: the ACM record of Bigham et al. (UIST 2010) spells the 10th author "Samual White" (kept as in the
record). For the EMNLP 2026 paper, the ACL Anthology lists the 4th author as "Subh Kasyap" while arXiv lists
"Shubh Kashyap" (the Anthology form is kept).

---

## 1. VizWiz: where the data comes from

- **`bigham2010vizwiz`**: Bigham et al., UIST 2010 (CORE). Introduced the VizWiz mobile app: blind users take a
  photo, record a spoken question, and get answers from web workers in nearly real time. The quikTurkit system
  recruits workers in advance. Field deployment with 11 blind participants. *Relation:* origin of the
  photos and questions we evaluate on. It also shows the human-in-the-loop baseline that AI assistants now replace.
- **`gurari2018vizwiz`**: Gurari et al., CVPR 2018 (CORE). VizWiz-VQA: over 31,000 visual questions from blind
  people, each with 10 crowdsourced answers. Images are often poor quality and the questions are spoken. 28.63% of
  visual questions are not answerable (at least half of the answers say "unanswerable" or "unsuitable image"). The
  "unsuitable image" vs. "unanswerable" answers separate image-quality failures from content failures.
  *Relation:* our evaluation data and our gold answerable/unanswerable label (RQ1, RQ2).
- **`antol2015vqa`**: Antol et al., ICCV 2015 (CORE). VQA dataset and its accuracy metric: an answer is 100%
  correct if at least 3 of 10 humans gave it, `min(#humans/3, 1)`, averaged over all 10-choose-9 annotator subsets.
  Answers are lowercased, numbers become digits, and punctuation and articles are removed. *Relation:* our accuracy
  on answerable items (Track C's `src/metrics.py` should cite this).
- **`chiu2020qualityissues`**: Chiu, Zhao & Gurari, CVPR 2020 (CORE). VizWiz-QualityIssues: 39,181 images taken
  by blind people. Five crowdworkers per image labelled whether the content is recognizable and which of six flaws
  appear (blur, too bright, too dark, obstruction, framing, rotation; plus "other" and "none"). A label counts as
  valid if at least 2 of 5 workers chose it (Sec. 3.1). 51.6% of images have a flaw. Framing (55.6%) and blur
  (41.0%) dominate; rotation is 17.5%; too dark 5.6%, too bright 5.3%, obstruction 3.6%. They propose recognizability
  and flaw classifiers. They also separate "unanswerable because unrecognizable" from "unanswerable because the
  content is out of view". *Relation:* gold flaw labels for RQ3, training data for the RQ4 probe. Their classifiers
  are the natural baseline for our router. The "≥2 of 5" rule is the dataset's own "present" threshold that the
  brief asks us to document (Track A).
- **`huh2024vizwizlf`**: Huh et al., **COLM 2024** (CORE). VizWiz-LF: 4.2k long-form answers to 600 VizWiz
  questions from expert describers and six VLMs (GPT-4V, Gemini, LLaVA, InstructBLIP, Qwen-VL-Chat, BLIP-2).
  - **Suggestion role:** of their sentence "functional roles", *Suggestion* is defined as "suggests retaking or
    improving the quality of a photo to get a better answer". So retake suggestions already appear in human and
    VLM long-form answers.
  - **Hallucination:** generated answers often hallucinate, especially on unanswerable questions.
  - **Abstention prompt:** raised abstention recall (e.g., LLaVA 0.14 → 0.74) but lowered abstention precision.
    GPT-4V over-abstained on answerable questions with unclear images.
  - **BLV evaluators:** found GPT-4V's repeated image-quality remarks repetitive unless they explained an answer
    failure.

  *Relation:* the direct predecessor of RQ1 and RQ2. In the part of the paper we read, we did not find a check of
  whether the retake suggestions name the image's actual flaws. RQ3 does that against crowd labels.

## 2. Privacy (ethics section, on-device motivation)

- **`gurari2019vizwizpriv`**: Gurari et al., CVPR 2019 (CORE). VizWiz-Priv: 8,862 regions showing private
  content across 5,537 images taken by blind people. Of these images, 1,403 are paired with questions, and 62% of
  those questions ask directly about the private content. *Relation:* justifies not redistributing images and
  blurring paper examples. It also shows that private content (letters, cards, medication) is common in exactly
  the photos people send to remote assistants. That is the privacy case for on-device models.
- **`akter2020uncomfortable`**: Akter et al., USENIX Security 2020 (CORE). Online survey with 155 visually
  impaired participants about privacy when camera-based assistance services show photos to human assistants.
  Concerns depend on who the assistant is and what the information is, and include concern for bystanders.
  *Relation:* empirical evidence that sending photos off-device has a privacy cost for this population. Careful:
  the study is about **human** assistants. Extending it to cloud AI is our argument, not their finding.

## 3. Abstention and unanswerable questions

- **`whitehead2022reliable`**: Whitehead et al., ECCV 2022 (CORE). Frames "reliable VQA" as preferring
  abstention over a wrong answer and analyses coverage vs. risk. Abstaining from softmax scores lets strong VQA
  models answer less than 7.5% of VQA v2 questions at 1% risk. A learned multimodal selection function raises
  coverage from 6.8% to 15.6% at 1% risk. Proposes *Effective Reliability*, which penalises wrong answers more than
  abstentions. *Relation:* our assistance score (−1 for hallucination, credit for correct abstention) follows the
  same idea. Cite it when justifying the weights (RQ2).
- **`liu2024llava15`**: Liu et al., CVPR 2024, LLaVA-1.5 (CORE). A short format instruction makes the model output
  "Unanswerable" when information is insufficient. On unanswerable VizWiz questions this rose from 11.1% to 67.8%.
  *Relation:* direct precedent that our C2 Abstain prompt works as a lever. What RQ2 adds is the cost on
  answerable items, measured across a model ladder.
- **`miyai2025upd`**: Miyai et al., ACL 2025 (OPTIONAL). Unsolvable Problem Detection: multiple-choice benchmarks
  where an LMM should withhold its answer because the answer is absent, the answer set is incompatible, or the
  image and question don't match. *Relation:* VLM-era abstention benchmark. Our setting is open-ended, and the
  unanswerability comes from real image-quality failures, not constructed mismatches.

## 4. Hallucination and low-level perception in VLMs

- **`li2023pope`**: Li et al., EMNLP 2023 (CORE). POPE: polling-based probing of object hallucination in large VLMs.
  Models hallucinate objects severely, especially objects that are frequent in instruction data or co-occur with
  objects in the image. *Relation:* the standard hallucination reference. Our "hallucination rate" is a different
  quantity: a confident answer on a gold-unanswerable item. Say this explicitly so reviewers do not conflate the two.
- **`rohrbach2018chair`**: Rohrbach et al., EMNLP 2018 (OPTIONAL). CHAIR metric for object hallucination in
  image captioning. Cite only if space allows.
- **`wu2024qbench`**: Wu et al., ICLR 2024 (CORE for RQ3). Q-Bench evaluates MLLMs on low-level perception
  (LLVisionQA, 2,990 images), low-level description (LLDescribe, 499 images) and quality assessment. MLLMs have
  "preliminary low-level visual skills" that are "still unstable and relatively imprecise". *Relation:* RQ3 asks
  exactly this question on blind users' photos. Can a VLM tell blur from darkness from framing well enough to give
  the right instruction?

## 5. Helping blind people take, or retake, usable photos (main HCI strand)

- **`jayant2011supporting`**: Jayant et al., ASSETS 2011 (CORE). Large survey of how blind people use cameras.
  EasySnap gives audio feedback while taking pictures of objects and people, and blind photographers took better
  photos with it. PortraitFramer followed, with a study of 15 blind and low-vision participants. *Relation:* the
  classic real-time aiming-guidance line that our post-capture guidance complements.
- **`vazquez2014assisted`**: Vázquez & Steinfeld, ACM TOCHI 2014 (CORE). An assisted-photography framework scores
  composition with an image model and gives audiovisual aiming feedback during capture. With it, blind participants
  took photos of quality similar to unassisted low-vision participants. Spoken directions were preferred over tones
  or silence. *Relation:* supports giving **spoken, directional** instructions (our MOVE_* vocabulary). The ASSETS
  2012 version is `doi:10.1145/2384916.2384934` if a conference cite is preferred.
- **`hong2022blind`**: Hong et al., ASSETS 2022 (OPTIONAL). MYCam gives real-time "descriptors" to blind users
  training a teachable object recognizer: object cropped or too small, hand in frame, photo blurred, variation
  across photos. Remote study with 12 blind participants: the descriptors helped even when error-prone, but training
  was tedious. *Relation:* flaw-specific feedback (blur, framing, hand obstruction) shown to blind users predates
  us. Their findings on cognitive load argue for 1–2 short actions, as in C3.
- **`mandal2023helping`**: Mandal, Ghadiyaram, Gurari & Bovik, IEEE TIP 2023 (CORE).
  - **Dataset:** the LIVE-Meta VI-UGC database of 40K images and 40K patches taken by visually impaired users,
    with 2.7M human quality judgments and 2.7M distortion labels.
  - **Predictor:** a quality-and-distortion predictor meant to give actionable feedback on *technical* distortions
    (blur, exposure, noise).
  - **Scope:** framing and other semantic quality are explicitly out of scope.

  *Relation:* non-VLM prior work on actionable quality feedback for blind photographers. It complements the RQ4
  router, which also covers framing and rotation.
- **`ohata2022pinf`**: Ohata, Kitada & Iyatomi, IEEE HONET 2022 (CORE). PINF ("Poor Image Notification Framework")
  is trained on **VizWiz-QualityIssues**. It predicts recognizability plus six flaws with ResNet50, EfficientNet-B4
  and ViT backbones. It tells the user the reasons for the flaws and asks for a retake until the image passes; only
  then does it caption. *Relation:* **this is close to our C4 router** (a quality classifier gates the downstream
  model and returns flaw-based retake feedback). Our differences: frozen CLIP/SigLIP embeddings with a linear probe,
  gating a VQA VLM rather than a captioner, and evaluation against answer accuracy, abstention, hallucination and
  cost. Cite it as the router's closest precedent.
- **`liu2024rightthisway`**: Liu et al., NeurIPS 2024 (CORE). **The closest prior work to C3 Guide.**
  - **Task:** "Directional Guidance". Can a VLM say how to adjust the camera when the image is insufficient to
    answer the question?
  - **Benchmark:** built from VizWiz validation unanswerable questions (~1.4k): 291 "reframing-answerable" and 230
    "unlikely to be answered" cases, plus 300 sufficient images from VizWiz-Grounding, 821 in total.
  - **Labels:** leave unchanged / left / right / up / down / none. Annotators could also mark "other actions" such as
    zoom, rotation and exposure, but these are not in the benchmark.
  - **Models:** zero-shot LLaVA-1.5 (7B/13B), InstructBLIP-7B and GPT-4o struggle on reframing cases. Fine-tuning on
    synthetic perturbation data helps. A CLIP linear-probe baseline gives little useful guidance.

  *Relation:* they already asked "can VLMs guide blind users to retake?" on VizWiz. Our differences:
  - **Flaw types:** we cover blur, obstruction, lighting, glare and rotation, not only direction.
  - **Labels:** we score guidance against the independent VizWiz-QualityIssues crowd labels.
  - **Joint evaluation:** we evaluate guidance together with answering, abstention and hallucination.
  - **Models:** we use a same-family size ladder (Haiku → Sonnet → Opus → Fable), add an on-device 1.6B model, and
    report cost.
- **`yang2024viassist`**: Yang et al., IEEE FMSys 2024 workshop (CORE).
  - **System:** VIAssist, LLaVA-style (CLIP ViT-L/14 + Vicuna-7B, LoRA), fine-tuned on 300 self-collected
    question–image–response triples (not VizWiz).
  - **Output:** it detects "undesired" images and gives free-text retake actions (e.g., move the camera left and
    take another photo).
  - **GPT-4V finding:** GPT-4V's retake advice was "general and high-level", and sometimes impractical (asking
    blind users to look at the photo).
  - **Evaluation:** BERTScore/ROUGE against references only. No check against flaw labels.

  *Relation:* early evidence that MLLMs can be steered toward retake actions. It also motivates our controlled
  vocabulary, which avoids unscoreable free-text advice and lets us score with crowd labels.
- **`garg2026trained`**: Garg et al., CHI 2026, Honorable Mention (CORE). Strongest recent HCI evidence.
  - **Survey:** 86 BLV participants.
  - **Data:** 1,859 VizWiz product images with VizWiz-QualityIssues-based flaw labels.
  - **Models:** GPT-4.1, Gemini 2.5 Flash, Llama 3.2 90B Vision and Molmo 72B.
  - **Result:** the best model drops from about 98% accuracy on images without quality issues to 75% with them,
    and accuracy falls further as issues compound.
  - **What participants asked for:** "It's not enough to just say the photo's not of good quality; you have to tell
    someone how to fix it."
  - **Authors' caution:** they warn against "placing the labor of taking good photos on the users". They recommend
    technical fixes, abstention and repair (e.g., inpainting) first.

  *Relation:* motivates RQ1 and RQ3. Their critique belongs in our Discussion. Guidance is a complement to model
  robustness, not a substitute.
- **`rahman2025customsight`**: Rahman et al., UIST 2025 Adjunct, 3 pages (OPTIONAL). CustomSight is LLM-powered.
  It gives task-aware, real-time framing guidance and captures automatically when the relevant content is in view.
  *Relation:* the real-time (video) direction listed in our Future Work.
- **Concurrent, not peer-reviewed, `garg2026answerorretake`** (OPTIONAL, cite only if we choose to acknowledge
  concurrent work).
  - **What it is:** "Answer or Retake?", a UW–Madison CS 771 course project (Fall 2026, repo created 2026-12-11).
  - **Router:** a 1.6M-parameter head on frozen CLIP ViT-B/16 predicts answerability and six flaws on VizWiz.
  - **VLMs:** fused with Qwen3-VL / Qwen2.5-VL "unanswerable" probabilities.
  - **Output:** a one-line retake instruction for the most likely flaw.
  - **Reported result:** the advised flaw matches a majority-marked crowd flaw for 69% of flagged photos (39% by
    chance).

  This overlaps heavily with our C4 router and RQ3 scoring. It is not a publication, but we should know about it,
  and a reviewer might too.

## 6. Assistive VQA apps and studies of them

- **`bemyeyes2026bemyai`**: official Be My AI product page (Be My Eyes) (CORE). The page names no underlying model.
  The company's official launch post (2023-08-07) says Be My AI is powered by OpenAI's GPT-4. That is a company blog
  post. If the paper states the GPT-4 fact, cite it as such or leave it out.
- **`microsoft2026seeingai`**: official Seeing AI page (Microsoft) (CORE).
- **`xie2025beyond`**: Xie et al., CHI 2025 (CORE). Peer-reviewed study of Be My AI: interviews with 14 visually
  impaired users plus analysis of Be My AI descriptions from participants and social media. Hallucinations and
  misreadings of social context were key limitations, and the tools often failed to grasp users' intent.
  *Relation:* hallucination in a deployed LMM assistant (RQ1 motivation).
- `garg2026trained` (above) also compares the two apps in its survey: 76.7% of respondents used Be My AI and 69.8%
  Seeing AI. Reactions to Be My AI's photo feedback and to Seeing AI's alignment beeps were mixed. Some
  participants complained that Be My AI says a photo is bad without saying how to fix it.
- **`choudhary2026smolvlblv`**: Choudhary et al., EMNLP 2026 (CORE, for honesty about the on-device claim).
  Smol-VL-BLV is a 500M VLM post-trained for BLV users (distillation + GRPO with a BLV reward for directional
  language, distances and hazards). It runs offline on a mid-range Android phone at about 450 MB. *Relation:*
  small on-device VLMs **are** now being built and evaluated for BLV users. Its tasks are navigation and scene
  description, not unanswerable VizWiz questions, abstention or retake guidance.

## 7. Methods we use

- **`radford2021clip`**: Radford et al., ICML 2021 (CORE). CLIP: contrastive image–text pretraining on 400M pairs.
  It also popularised linear-probe evaluation of frozen features. *Relation:* candidate frozen encoder for the
  RQ4 router.
- **`zhai2023siglip`**: Zhai et al., ICCV 2023 (CORE). SigLIP replaces the softmax contrastive loss with a pairwise
  sigmoid loss. *Relation:* the other candidate encoder. Cite whichever Track/Sprint 3 actually uses (or both).
- **`alain2017probes`**: Alain & Bengio, ICLR 2017 Workshop (OPTIONAL). Linear classifier probes on frozen
  intermediate features. *Relation:* the "linear probe" term. Cite it if the paper explains the probe idea;
  otherwise CLIP's linear-probe protocol is enough.
- **`mcnemar1947note`**: McNemar, Psychometrika 1947 (CORE). Test for paired proportions. *Relation:* paired
  comparisons of conditions on the same items (abstain vs. answer, correct vs. incorrect).
- **`holm1979simple`**: Holm, Scand. J. Statistics 1979 (CORE, `[VERIFY]` issue number in a browser). Step-down
  multiple-testing correction. *Relation:* correcting the family of McNemar tests.
- **`efron1979bootstrap`**: Efron, Annals of Statistics 1979 (CORE). The bootstrap. *Relation:* 95% CIs with 1000
  resamples in the main table.

## 8. Models and software

- **`anthropic2026models`** (CORE): Claude "Models overview" page. On 2026-12-13 it lists the API IDs
  `claude-haiku-5-5`, `claude-sonnet-5-5`, `claude-opus-5-5` and `claude-fable-5-2`. The page also links one
  system card per model. Add those as separate entries only if the paper cites model-specific safety or eval
  claims.
- **`liquidai2026lfm25vl`** (CORE): LFM2.5-VL-1.6B model card on Hugging Face (LFM Open License v1.0). GGUF
  weights, including Q4_K_M, are in `LiquidAI/LFM2.5-VL-1.6B-GGUF`.
- **`amini2025lfm2`** (OPTIONAL): LFM2 Technical Report (arXiv:2511.23404, 33 authors). The LFM2.5-VL model card
  asks users to cite it. It covers LFM2-VL; no separate LFM2.5 report was on arXiv on 2026-12-13.
- **`ggml2026llamacpp`** (CORE): llama.cpp, MIT license, "The ggml authors". Build b13186 (commit d3178706c44c,
  2026-12-11), the version in `configs/local_model.yaml`.

## 9. Verified, but left out of the bib (add if needed)

| Paper | Venue | DOI / id | Why optional |
|---|---|---|---|
| Brady et al., "Visual challenges in the everyday lives of blind people" | CHI 2013 | 10.1145/2470654.2481291 | VizWiz Social motivation; overlaps with Bigham 2010 + Gurari 2018 |
| Lee et al., "Revisiting Blind Photography in the Context of Teachable Object Recognizers" | ASSETS 2019 | 10.1145/3308561.3353799 | real-time object-location feedback; Hong 2022 covers the line |
| Vázquez & Steinfeld, "Helping visually impaired users properly aim a camera" | ASSETS 2012 | 10.1145/2384916.2384934 | conference version of the TOCHI paper |
| Gonzalez Penuela et al., "Investigating Use Cases of AI-Powered Scene Description Applications for BLV People" | CHI 2024 | 10.1145/3613904.3642211 | AI description app diary study (own app, not Seeing AI) |
| Gonzalez Penuela et al., "How MLLMs Support Access to Visual Information: A Diary Study With BLV People" | CHI 2026 | 10.1145/3772318.3793266 | participants asked for proactive retake suggestions |
| Adnin & Das, "'I look at it as the king of knowledge'…" | ASSETS 2024 | 10.1145/3663548.3675631 | blind users of ChatGPT / Be My AI; hallucination and verification |
| Alharbi et al., "Misfitting With AI: How Blind People Verify and Contest AI Errors" | ASSETS 2024 | 10.1145/3663548.3675659 | error verification; users wanted capture-time feedback |
| Tsutsui et al., "'I Am a Blind Seller!'…" | CHI EA 2025 | 10.1145/3706599.3720150 | audio-assisted product photography + GenAI |
| Goyal et al., "Making the V in VQA Matter" (VQA v2) | CVPR 2017 | 10.1109/CVPR.2017.670 | not needed for the metric |

Seen but **not** cited (preprints or off-topic): VLM-UQBench (arXiv:2602.09214, VizWiz-derived uncertainty
benchmark, no venue found), ShutterMuse (arXiv:2606.25763, capture-time photography guidance for sighted users),
BLaVe-CoT (arXiv:2509.06010).

---

## Gap we fill

**What is already done (be explicit about it in the paper):**
- **VLMs, abstention and hallucination on VizWiz.** VLMs hallucinate on unanswerable VizWiz questions, and abstention
  prompting helps but over-abstains (`huh2024vizwizlf`). A one-line "Unanswerable" instruction moves LLaVA-1.5
  from 11% to 68% abstention on unanswerable VizWiz items (`liu2024llava15`).
- **Image quality degrades VLMs.** Accuracy drops sharply on blind users' flawed photos, and BLV users explicitly ask
  to be told *how to fix* a photo (`garg2026trained`).
- **VLM retake guidance.**
  - **Directional guidance:** VLMs generating retake/reframing guidance for VizWiz has been benchmarked, limited to
    left/right/up/down (`liu2024rightthisway`).
  - **Free-text retake actions:** fine-tuned MLLMs have produced free-text retake actions (`yang2024viassist`).
  - **In long-form answers:** retake suggestions already occur in long-form VLM answers (`huh2024vizwizlf`).
- **Non-VLM flaw classifiers.** Classifiers trained on VizWiz-QualityIssues have gated a downstream model and told
  users which flaw to fix (`ohata2022pinf`; see also `chiu2020qualityissues`, `mandal2023helping`).
- **Concurrent work.** A concurrent course project (`garg2026answerorretake`, Dec 2026) combines a frozen-CLIP flaw
  head with small Qwen VLMs to answer-or-retake on VizWiz.
- **Small VLMs for BLV users.** Small on-device VLMs for BLV users exist (`choudhary2026smolvlblv`).

So **"VLMs that explain how to retake the photo" is not new on its own**, and neither is "a flaw classifier as a
router".

**What we add (the defensible contribution):**
1. **Answer, abstain or guide in one evaluation.** We compare all three behaviours on the same real VizWiz items,
   with the official accuracy, abstention P/R/F1 and a hallucination rate defined on gold-unanswerable items.
   Prior guidance work evaluates guidance alone; prior abstention work evaluates abstention alone.
2. **Guidance scored against independent crowd flaw labels.** We cover the full VizWiz-QualityIssues taxonomy (blur,
   framing, obstruction, dark, bright, rotation). `liu2024rightthisway` covers framing direction only and uses its
   own annotations; `yang2024viassist` uses text-similarity metrics.
3. **A same-family size ladder plus an on-device 1.6B model.** Haiku → Sonnet → Opus → Fable, plus LFM2.5-VL-1.6B
   on a laptop CPU with llama.cpp, with cost and latency per query, and a reasoning-effort ablation (RQ5). We know
   of no prior work that measures whether bigger or more-reasoning models hallucinate less on blind users'
   unanswerable photos.
4. **The router as a cost–accuracy trade-off.** We test a frozen-embedding linear probe as a router in front of
   modern VLMs and report how much VLM spend it saves and what it costs in accuracy and abstention. PINF gated a
   captioner and reported captioning metrics only.

Wording to use: *"Prior work has shown that VLMs can be prompted or fine-tuned to suggest reframing
[liu2024rightthisway, yang2024viassist] and that flaw classifiers can trigger retake prompts [ohata2022pinf]. We
contribute a joint evaluation of answering, abstaining and guiding on real blind users' photos, score guidance
against crowd-labelled flaws across all six flaw types, and compare a model-size ladder, an on-device model and a
cheap router on accuracy, hallucination and cost."*

Also acknowledge in the Discussion that guidance shifts work onto blind users (`garg2026trained`). Present it as a
fallback when the model cannot answer, not as a replacement for robust models.
