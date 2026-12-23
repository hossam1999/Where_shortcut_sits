# How accepted BMC Medical Imaging papers are built (2026-12-23)

**Source.** PubMed Central open-access dataset on AWS (registry.opendata.aws/ncbi-pmc; NLM is the source). 41 BMC Medical Imaging papers of 10 August to 1 October 2026 were found by scanning article numbers, not by topic. 24 of them are AI or radiomics
papers and were measured by script (XML; words exclude tables and captions). Read in full: self-supervised bowel obstruction (PMC13749971) and, from J Imaging Inform Med, Mask of Truth (PMC12920878). Key passages read: PMC13750015, PMC13891194, PMC13879003, PMC13879176,
PMC11295341 (skin lesions, 2024) and PMC11094145 (shortcut learning, another journal).
**Limits.** One journal, two months, accepted papers only: this shows what is usual, not what causes acceptance. The journal's guideline pages and the published reviewer reports could not be opened from this session. Pattern counts come from keyword rules and are approximate.

## Size
| | 24 BMC papers, median (middle half) | Our manuscript now |
|---|---|---|
| Abstract | 280 words (259–325) | 327 |
| Main text | 4,920 words (4,277–6,070) | about 3,730 |
| Introduction | 614 (479–764) | about 300 |
| Methods | 1,517 (1,387–2,329) | about 690 |
| Results | 1,333 (1,050–2,299) | about 1,950 |
| Discussion and conclusions | 1,315 (1,076–1,514) | about 780 |
| Tables | 4 (3–6) | **13** |
| Figures | 6 (5–8) | **3** |
| References | 33 (31–41) | 30 |

## Habits (papers out of 24)
Result shown as a plot 24; limitations 23; ethics statement 23; a clinician or human reader mentioned 23; Figure 1 is a workflow or design 21; stated aim 20; external or independent test 19; p-values 19; statistics subsection 17; contributions listed 17; abbreviations 16;
example images 15; data on request 15; supplement 13; "first study" claim 5; public code 4.

## Usual shape
1. **Background:** the clinical problem, what is done now, what is missing, then the aim and contributions in the last paragraph.
2. **Methods:** ethics, data, model, training details, comparators, statistical analysis. One block, after the background.
3. **Results:** one plain heading per question, in the order of the methods. A figure carries the main result.
4. **Discussion:** opens by restating the main finding, compares with earlier work, says what it means in the clinic, then strengths, then a numbered limitations paragraph.
5. **Conclusions:** 50 to 180 words.

## What this means for our manuscript
- **Rebalance, do not only cut.** The text is shorter than usual; the tables are the problem.
- Tables 13 → 5: data sets; classifiers compared; the location interaction in all cohorts including hair; published methods; performance on unmodified images. The rest moves to the supplement.
- Figures 3 → 6 or 7: study design; example photographs (disc and hair, inside and outside, with and without the mask); response to position; interaction in five cohorts; what each training step adds; comparison with published methods.
- Methods about 690 → 1,500 words, so that a reader can follow the study without the supplement. All methods in one place: some now sit inside the Background.
- Background about 300 → 600 words, with a clinical opening, the gap, the aim and three contributions.
- Discussion about 780 → 1,200 words: main finding first, earlier work, clinical meaning, strengths, limitations.
- Plain headings and a normal reference list instead of reference tables. Statistical analysis as its own subsection. A clinical trial number line ("not applicable", to be confirmed by the authors).
- **Keep what is better than usual here:** registration before scoring, intervals on every contrast, reproduced competitors, several cohorts, and negative results in the main text.
- **Open weakness:** almost every paper has a clinician or human reader. We have none.
