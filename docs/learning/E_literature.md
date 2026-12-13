# Track E — Literature: concepts explained (beginner-friendly)

## 1. Why verify citations at all?
A citation is a promise to the reader: *this paper exists, these people wrote it, and it says what I say it
says*. Wrong citations are common, even in published papers: a wrong year, a missing author, a preprint cited
as if it were peer-reviewed, or a paper that does not exist (an invented "hallucinated" reference). Reviewers
check, and one fabricated reference can sink a submission. Our rule: every entry in `paper/references.bib` has
a comment saying where it was checked, or a `[VERIFY]` flag saying what is still uncertain.

Example from this project: the brief cited VizWiz-LF (Huh et al.) as **COLM 2025**. OpenReview and the arXiv
record both say **COLM 2024**. Without checking, the paper would have shipped with the wrong year.

## 2. How to verify a citation, step by step
1. **Find the authoritative record**, not a blog or a citation copied from another paper. In rough order of
   preference:
   - **Publisher or proceedings page.** For example: ACM DL (CHI, UIST, ASSETS, TOCHI), IEEE Xplore, CVF Open
     Access (CVPR/ICCV), ACL Anthology (ACL/EMNLP), PMLR (ICML), the NeurIPS proceedings, USENIX, Springer (ECCV).
   - **DOI registry records.** A **DOI** (Digital Object Identifier, e.g. `10.1145/2651380`) is a permanent ID.
     `https://doi.org/<DOI>` resolves it to the publisher page. Asking doi.org for BibTeX
     (`curl -LH "Accept: application/x-bibtex" https://doi.org/<DOI>`) returns the metadata the publisher
     deposited with **Crossref**.
   - **OpenReview** for conferences that review there: ICLR, COLM, NeurIPS submissions.
   - **arXiv** for preprints. arXiv is *not* peer review. The "comments" field often says where a paper was later
     accepted, but always confirm that at the venue itself.
   - **DBLP**, a computer-science bibliography that cleans author names and venues. (It blocked automated access
     from this machine with a bot check, so we used Crossref and the venue pages directly.)
2. **Check each field:**
   - every author, **in order**, with correct spelling and accents (`V{\'a}zquez`);
   - exact title;
   - venue (main conference vs. workshop vs. extended abstract);
   - year;
   - pages, article number, volume;
   - DOI or arXiv id.
3. **Watch for the classic traps:**
   - **Preprint vs. published version.** Cite the published one if it exists. The title or author list can change
     between versions. In our EMNLP 2026 paper, arXiv says "Shubh Kashyap" and the Anthology says "Subh Kasyap".
   - **Two paginations.** CVF Open Access PDFs and IEEE Xplore number pages differently. For SigLIP, CVF gives
     11975–11986 and IEEE gives 11941–11952. Pick one source and use it consistently. We use IEEE pages
     together with the IEEE DOI.
   - **Article numbers.** Modern ACM papers have an *article number* instead of page ranges.
   - **DOIs that don't exist.** Some sources claim Holm (1979) has DOI `10.2307/4615733`, but doi.org says
     "DOI Not Found". Never paste a DOI you have not resolved.
   - **Workshop and adjunct papers.** They are peer-reviewed lightly, if at all. Label them honestly.
     VIAssist is a *workshop* paper; CustomSight is a 3-page *UIST Adjunct* paper.
   - **Web pages and software.** Cite the official page with an access date (`lastaccessed`). Use the company or
     the project as the author. For llama.cpp, the license names "The ggml authors".
4. **Read enough of the paper to support your sentence about it.** The abstract is the minimum. For any claim that
   carries weight in your argument, read the relevant section. Example: Antol et al. define the VQA accuracy as
   `min(#humans/3, 1)` in the main text, and the "average over 10-choose-9 annotator subsets" is in footnote 2.
   So VQA v2 is not needed for the metric.
5. **If you cannot confirm something, say so.** Keep the entry and mark it `[VERIFY] <reason>`. Never fill the gap
   from memory.

## 3. How to read (and write) a related-work section
A related-work section is not a list of summaries. It **positions** your paper. It shows that you know the
field, credits the people whose ideas you build on, and makes clear what is new.

- **Organised by theme, not by paper.** Ours has six themes: VizWiz data, privacy, abstention, hallucination,
  photo guidance for blind users, and assistive apps. Each paragraph ends with how *our* work relates.
- **Each citation answers "so what?"** Example: "Huh et al. found VLMs hallucinate on unanswerable VizWiz questions
  and that abstention prompts over-abstain; we measure this across a model-size ladder and add guidance."
- **The gap claim is the most dangerous sentence in the paper.** "No prior work does X" is a falsifiable claim.
  Before writing it, search hard for X:
  - by keywords, at the relevant venues (CHI, ASSETS, UIST, CVPR, NeurIPS);
  - in papers that cite the key dataset;
  - on GitHub and arXiv for concurrent work.

  In this project the search found that VLM retake guidance on VizWiz already exists (Liu et al., NeurIPS 2024,
  "Right this way"). So we narrowed our claim to what is actually new: a *joint* evaluation of answer / abstain /
  guide, scored against crowd flaw labels across all six flaw types, along a model ladder with an on-device model
  and a cost-saving router.
- **Red flags when reading someone else's related work:**
  - only very old or very self-cited references;
  - "first to" claims without a search;
  - a closely related paper described vaguely, as if to hide the overlap;
  - preprints presented as established results.

## 4. Glossary
- **Peer review:** experts evaluate a paper before publication. Main-track conference papers (CHI, NeurIPS, CVPR)
  are fully reviewed. Workshop papers, extended abstracts (CHI EA) and adjunct demos (UIST Adjunct) are reviewed
  more lightly. arXiv preprints, blogs and GitHub repos are not reviewed.
- **Proceedings vs. journal:** conference proceedings (CHI, ASSETS) are the main venue in CS and HCI. Journals
  (TOCHI, TACCESS, IEEE TIP) have longer review cycles and allow longer papers.
- **BibTeX / `.bib`:** a plain-text database of references. LaTeX prints only the entries you `\cite`, so a
  verified optional entry in the `.bib` costs nothing. The ACM template's `ACM-Reference-Format` style uses
  fields such as `doi`, `articleno`, `numpages` and `lastaccessed`.
- **Crossref:** the DOI registration agency used by ACM, IEEE, Springer and ACL. Its metadata comes from the
  publisher.
- **Concurrent work:** a closely related paper that appears while you are working, too late for you to build on
  it. It is good practice to acknowledge it honestly instead of ignoring it.

## 5. Interview questions and answers

**Q1. What is the closest prior work to your project, and how is yours different?**
Two papers. Liu et al. (NeurIPS 2024, "Right this way") built a VizWiz benchmark where a VLM must say how to move
the camera (left/right/up/down) when the image is insufficient. They found zero-shot VLMs, including GPT-4o,
struggle on reframing cases. Ohata et al. (HONET 2022) trained a flaw classifier on VizWiz-QualityIssues that
tells users which flaw to fix before an image is captioned.

We differ in four ways:
- we evaluate answering, abstaining and guiding *together* on the same items;
- we score guidance against independent crowd flaw labels for all six flaw types, not just framing direction;
- we compare a same-family model-size ladder plus a 1.6B on-device model, with cost;
- we test whether a cheap linear-probe router improves the accuracy–abstention–cost trade-off.

**Q2. Why does the VizWiz dataset matter for HCI and not just for computer vision?**
It is one of the few VQA datasets that came from a real assistive use case. Blind people took the photos and asked
spoken questions about their own needs, through the VizWiz app (Bigham et al., UIST 2010). So the failure modes
are the real ones: blur, bad framing, fingers over the lens, and private documents (VizWiz-Priv). In the original
release, 28.63% of the visual questions were unanswerable (Gurari et al., CVPR 2018). The exact share in our split
is in `docs/dataset_card.md`. An assistant that answers anyway can mislead someone
about medication or money. That is a human-centred harm, not just a lower benchmark score.

**Q3. Your "hallucination rate" is not the same as POPE or CHAIR. Why define it differently?**
POPE and CHAIR measure *object* hallucination: mentioning objects that are not in the image. Our concern is
different. A confident answer to a question that humans judged unanswerable from that photo is the failure that
matters to a blind user. So we define hallucination as a non-abstaining answer on a gold-unanswerable item. We cite
POPE as the standard notion and state clearly that ours is task-specific. This follows the "abstain rather than
answer incorrectly" framing of Whitehead et al. (ECCV 2022).

**Q4. Isn't asking blind users to retake photos just shifting work onto them?**
Yes, that is a real critique. Garg et al. (CHI 2026) make it explicitly and argue for making models robust first.
But their survey participants also said that being told a photo is bad without being told how to fix it is not
enough. Our position: guidance is a fallback for when the model genuinely cannot answer. It replaces a
hallucinated answer or a bare "I can't tell", not a robust model. We also keep it short (1–2 actions), because
studies of real-time photo feedback (Hong et al., ASSETS 2022) found that too much feedback becomes tedious.

**Q5. How did you make sure your citations are correct?**
- **Sources:** every entry was checked against the publisher, proceedings or registry record: CVF, ACL Anthology,
  OpenReview, PMLR, NeurIPS, USENIX, or Crossref DOI records for ACM, IEEE and Springer.
- **Comments:** each `.bib` entry has a comment with the URL used.
- **Discrepancies:** that check found three. The VizWiz-LF venue year was wrong in our brief (COLM 2024, not
  2025). The CVF and IEEE page ranges disagree for CVF papers. One "DOI" that appears in secondary sources does
  not resolve.
- **Open items:** the one entry I could not confirm at the source (JSTOR blocks automated access) is marked
  `[VERIFY]` with the reason.
- **Novelty search:** I searched specifically for prior work that would weaken our novelty claim, found some, and
  narrowed the claim accordingly.
