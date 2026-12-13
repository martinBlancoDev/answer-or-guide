# Track F: the quality-flaw probe and the C4 router (Sprint 3)

What this track built:
- a frozen image encoder (SigLIP) that turns every photo into a vector;
- a linear probe that reads "is this photo unrecognizable / blurry / too dark / ..." from that vector;
- a router (condition C4) that either gives retake instructions immediately, without calling an expensive
  vision–language model (VLM), or uses the VLM's plain answer (C1).

This page explains each idea from scratch. Engineering details are in `docs/router.md`.

---

## 1. Image embeddings

An **embedding** is a list of numbers, here 768 of them, that summarises an image. A neural network
produces it, after being trained so that similar images get similar vectors. You can then do simple
arithmetic on images: compare them with a dot product, or feed them to a small classifier.

Analogy: a librarian who has seen millions of books can describe any new book in a few hundred words
("cookbook, Italian, photographs, old print"). You do not need to read the book yourself. You learn
from the librarian's summary.

In this project the vector comes from **SigLIP ViT-B/16**:
- "ViT-B/16" means a Vision Transformer, Base size, that cuts the 224×224 image into 16×16-pixel patches
  (14×14 = 196 patches);
- "SigLIP" is how it was trained: on image–text pairs from the web, with a *sigmoid* loss that scores every
  image–caption pair as match / no-match independently. CLIP instead uses a softmax over the whole batch.

We store two vectors per image:
- `pooled`: the model's own summary, produced by an attention-pooling head;
- `mean_tokens`: the average of the 196 patch vectors.

The second may keep more "low-level" information (blur, brightness) that the summary throws away. The probe
can try both.

## 2. Frozen encoders and transfer learning

**Frozen** means we never change the encoder's weights. We only *use* it. This is a form of **transfer
learning**: knowledge learned on one huge dataset is reused for a new, smaller task.

Why freeze?
- **Cheap.** Training a ViT needs GPUs. Running it once per image on a CPU is feasible (0.89 s/image here).
- **Little data needed.** Only the tiny probe on top is trained.
- **No overfitting of the big model** to our ~30k images.
- **Reproducible.** Anyone with the same checkpoint (pinned commit + sha256) gets the same vectors.

The cost is that the encoder was never taught "blur" or "finger on the lens" explicitly. We bet that its
general-purpose features already contain that information, and the probe tests the bet.

## 3. Preprocessing: what exactly does the encoder see?

A model expects inputs in the format it was trained with. For SigLIP this means (from its
`preprocessor_config.json`):
- resize to 224×224 (bicubic);
- divide by 255;
- subtract 0.5 and divide by 0.5, so pixel values lie in [-1, 1].

Two choices matter for *quality flaws*:
- **Squash vs crop.** CLIP-style processors resize the short side and then cut out the centre square.
  That throws away the edges, which is exactly where a finger (OBS) or a cut-off object (FRM) appears.
  SigLIP squashes the whole frame into the square instead, so nothing is lost.
- **EXIF orientation.** Phones often save the pixels sideways plus a tag saying "rotate me for display".
  We deliberately *ignore* the tag, the same policy as the images sent to the VLMs. Rotation is one of the
  flaws we study, and the crowd labels describe the stored (sideways) image.

We re-implemented the processor with Pillow and NumPy and checked it against the official one: the largest
difference was 0.00000012.

## 4. Linear probes

A **linear probe** is the simplest classifier you can put on top of an embedding: a weighted sum of the
768 numbers plus a bias, squashed into a probability with the logistic (sigmoid) function:

    P(flaw | image) = sigmoid(w · x + b)

It is called a *probe* because it asks: "is this information **linearly readable** from the frozen
features?" A high score means the encoder already "knows" about the flaw. We standardise each feature
first (mean 0, variance 1), so that one large-valued feature does not dominate.

**Regularisation (`C`).** Logistic regression adds a penalty on large weights. `C` is the *inverse*
strength:
- small C = strong penalty = simpler model;
- large C = weak penalty = more freedom to overfit.

We pick C per label with cross-validation (section 6).

## 5. Multi-label classification

A photo can be blurry **and** too dark **and** badly framed at the same time. That is **multi-label**: each
label is a separate yes/no question. This differs from *multi-class*, where exactly one answer is right.

We use the simplest correct approach, **binary relevance**: one independent logistic regression per label
(unrecognizable, BLR, FRM, OBS, DRK, BRT, ROT, and OTH as a report-only extra). The targets use the
dataset's own rule: a label is "present" if at least 2 of the 5 crowd workers chose it.

We did not train OTH ("other") for guidance. It is rare (0.8%), its reasons are free text, and "other" is
not an instruction a blind user can act on.

## 6. Cross-validation, out-of-fold predictions and held-out data

- **K-fold cross-validation (CV).** Split the training data into 5 parts. Train on 4 parts, score on the
  5th, and rotate. The average score estimates how a setting (here, C) performs on unseen data.
  *Stratified* folds keep the share of positives equal in every fold, which matters for rare labels.
- **Out-of-fold (OOF) predictions.** Every training image gets a prediction from a model that did *not* see
  it. We use these honest predictions to choose each label's decision threshold, and later to train the
  "learned gate".
- **Held-out split.** Before any of this, 20% of the training pool is set aside. The final per-label
  metrics are computed only on that part. CV is used for *choosing*; the held-out part is used for
  *reporting*.

## 7. Class imbalance and class weights

Only 3.6% of images have an obstruction (OBS). A model that always says "no obstruction" is 96% accurate
and completely useless. With `class_weight="balanced"`, each class gets weight `n / (2 · n_class)`, so the
few positives count as much in total as the many negatives. The model is then pushed to actually find them.

Side effect: the output probabilities are no longer the real frequencies. They are "balanced" scores.
That is fine here, because every decision threshold is chosen on held-out or OOF data, not assumed to be 0.5.

## 8. AUROC vs F1 (and average precision)

- **AUROC.** Take a random positive image and a random negative one. AUROC is the probability that the
  model gives the positive the higher score. 0.5 is chance; 1.0 is perfect. It does **not** depend on a
  threshold or on how rare the label is. That makes it good for comparing labels and encoders.
- **F1.** The harmonic mean of precision (of the photos flagged, how many really have the flaw?) and recall
  (of the photos with the flaw, how many were flagged?). It **does** depend on the threshold and on
  prevalence. It describes the yes/no decisions the router will actually make.
- **Average precision (AP).** The area under the precision–recall curve. It is more informative than AUROC
  when positives are very rare, because AUROC can look good even when most flagged items are false alarms.

We report all three per label, plus F1 at 0.5 for reference.

## 9. Why dev ≠ eval, and leakage

Any number you *tune* on a dataset becomes optimistic on that dataset. So the project keeps:
- **the training pool** (~29k QualityIssues images) for the probe;
- **dev** (300 items) for choosing τ and the gate;
- **eval** (1,500 items), touched once at the end.

**Leakage** means information from the test data sneaking into training, which makes results look better
than they are. Here, the eval and dev photos must never be in the probe's training data. Three independent
checks enforce this:
- the pool excludes them;
- the training store refuses to write them;
- training refuses to read them.

## 10. Threshold tuning under a constraint (τ)

The router has one knob, τ: route to guidance if P(unrecognizable) ≥ τ.
- Lower τ: more photos get retake instructions. That catches more unanswerable questions (better abstention
  recall) but also blocks some answerable ones (lower accuracy).
- Higher τ: closer to plain C1.

The plan turns this trade-off into a **constrained optimisation**: choose the τ with the best abstention F1
*among those* whose accuracy on answerable items is at most 2 points below C1's.

We try every distinct value as a candidate (midpoints between sorted scores), plus "+∞", which never
routes and equals C1. The +∞ candidate guarantees a valid answer. If +∞ wins, the honest conclusion is "for
this model the router does not help at this budget".

Because dev is small, we also **bootstrap**: resample dev with replacement 200 times, re-tune τ each time,
and report how much τ moves.

## 11. Routing, cascades and cost

A **cascade** sends every request to a cheap model first and escalates only the hard or ambiguous ones to an
expensive model. Our router is a two-stage cascade:
- a cheap local check (an encoder pass plus a dot product) answers "this photo is unusable; here is how to
  retake it";
- everything else goes to the VLM.

Benefits:
- **Cost.** Routed items make no API call. Savings = (share of routed items) × (cost per call).
- **Latency.** The template answer is immediate, apart from the probe time.
- **Privacy.** For routed items, the photo never leaves the device.

The risk is routing an answerable question by mistake. That is exactly what the 2-point accuracy constraint
limits. Because C4 reuses cached C1 answers, we can evaluate it **offline** at no extra cost: the same C1
answer would have been produced if the router had sent the item to the VLM.

## 12. Engineering for a shared laptop: resumable, sharded jobs

Embedding 30k images on a CPU takes hours, and the machine is shared. So the job:
- checks free RAM before loading the model and stops itself if RAM runs low;
- uses at most 2 threads;
- writes results in **shards** of 256 images with an *atomic* write (write a temp file, then rename), so a
  crash never leaves half a file;
- resumes by skipping image names that are already stored.

The rule "time 100 images first" turned a guess into a number: 0.89 s/image, so about 7.7 h for everything
or 2.9 h for a 10k stratified subsample.

---

## Interview questions and answers

**Q1. Why use a frozen encoder plus a linear probe instead of fine-tuning a CNN on VizWiz-QualityIssues?**
A frozen encoder with a linear probe needs only one forward pass per image and a few minutes of
logistic-regression training on a CPU. It cannot overfit the big network to ~30k images, and it is fully
reproducible from a pinned checkpoint. The probe also answers a scientific question: is image quality
linearly readable from general-purpose features? Fine-tuning would probably score higher, but it needs a GPU,
more tuning and more data care. For a router whose job is cheap triage, the probe is the right first step.
Fine-tuning would be an ablation.

**Q2. Your obstruction label is present in only 3.6% of images. How do you train and evaluate it?**
Training: class-balanced weights (`n / (2·n_c)`), so positives are not drowned out. Stratified CV folds
guarantee positives in every fold. Evaluation: AUROC, which is threshold- and prevalence-free, plus average
precision and F1, which show how useful the yes/no decisions are when positives are rare. The decision
threshold is chosen on out-of-fold predictions, never at a default 0.5, because class weighting shifts the
probabilities.

**Q3. What is the difference between AUROC and F1, and which do you use for what?**
AUROC measures ranking quality: the chance that a random positive scores above a random negative. It needs no
threshold and is insensitive to prevalence, so it is good for comparing labels or encoders. F1 measures the
quality of the actual decisions at one threshold and depends on prevalence. I select C by CV AUROC, choose
thresholds by OOF F1, and report both, plus average precision for the rare labels.

**Q4. How did you choose τ, and why not on the eval set?**
On dev, per model: maximise abstention F1 subject to answerable accuracy not dropping more than 2 points
below C1. The candidates are midpoints between sorted dev scores, plus +∞ (never route), so a valid solution
always exists. Tuning on eval would make the eval number optimistic, because τ would be fitted to the same
noise we then measure. With only 300 dev items I also bootstrap the tuning to show how stable τ is.

**Q5. How do you know the router's cost savings are real if you never ran C4 against the API?**
C4 is deterministic given two things: the probe's score and the model's C1 answer. For items routed to
"answer", the VLM call would be exactly the C1 call we already cached, with the same prompt, image, model and
effort. For items routed to guidance, no call is made. So cost(C4) is the sum of the cached C1 costs of the
answer-routed items, and savings are the cached costs of the routed ones. The probe's own cost is local CPU
time, which we measured and report separately (latency, not dollars).
