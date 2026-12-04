# Publishing the paper as a free preprint

## Recommended: arXiv (free, indexed by Google Scholar, permanent identifier)

Category: **cs.LG** (Machine Learning). Cross-list: **eess.SP** or **stat.ML**.

### 1. Check that it compiles (5 minutes)
1. Go to <https://www.overleaf.com> (free account) → *New Project* → *Upload Project*.
2. Upload `../paper_arxiv_submission.zip` (it contains `main.tex` and `figures/`).
3. Compiler: pdfLaTeX (default). Press *Recompile* and read the PDF.
   The file uses only standard packages (lmodern, amsmath, graphicx, booktabs, adjustbox, caption, hyperref, xurl).

### 2. Before submitting
- Authors of this version: Kalana Wijekoon Mudiyanselage Gamagedara and Navaratnaraja Hariharan
  (`AUTHORS_PAPER` in `src/content.py`). Student numbers are deliberately left out of the public preprint.
  The supervisor, Petri Välisuo, is thanked in the acknowledgements; the supervisor's e-mail is not printed.
- Every author listed must agree to the submission. One of you is the *submitter* and becomes the arXiv contact.
- arXiv requires an institutional e-mail or an **endorsement** for first-time submitters in cs.LG.
  With a `@uwasa.fi` address you may be endorsed automatically; otherwise ask your supervisor
  (an arXiv author in cs) to endorse you: <https://info.arxiv.org/help/endorsement.html>.
- Ask your supervisor whether the course allows public posting of the paper.

### 3. Submit
1. <https://arxiv.org/submit> → log in → *Start new submission*.
2. Licence: CC BY 4.0 is the usual choice.
3. Upload `paper_arxiv_submission.zip`. arXiv compiles it itself; check the generated PDF.
4. Metadata: copy the title and abstract from `main.tex` (plain text, no LaTeX commands),
   comments: "9 figures, 11 tables. Code: <link to your repository>".
5. The paper appears after moderation, usually within 1–2 working days.

## Alternatives (no endorsement needed)
- **Zenodo** (<https://zenodo.org>, CERN): upload the PDF *and* the code/data folder; you get a DOI immediately.
  Good for linking the code to the paper.
- **TechRxiv** (<https://www.techrxiv.org>, IEEE): engineering preprints, free, moderated.

## Note on the data
The FD001 files are NASA public data. Cite Saxena & Goebel (2008) (already in the references); you may
include the data on Zenodo or link to the NASA repository instead.
