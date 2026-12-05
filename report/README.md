# HateXplain Revisited — Group 13

This directory contains the English IEEE conference report and its editable LaTeX sources.
The code and results used for this edition are available at the [Group 13 code snapshot](https://github.com/ledinhminhquan/Lab03_Hatexplain/tree/f2c21981e121fb6f7446ee464d0391d03790f33d).
The experiment revisions in the run records refer to the original training repository.

## Read or edit

- [Compiled paper](HateXplain_Lab03_report.pdf)
- [LaTeX entry point](main.tex) and [section files](sections/)
- [Team responsibilities and individual assessments](sections/statement.tex)
- [Bibliography](references.bib), [tables and numeric macros](generated/), [figure PDFs](figures/)

The numerical tables and figures are included so that typesetting does not require a training run or dataset download.
Internal references, citations and external links are clickable and retain black text. Thin red, green and cyan outlines distinguish their destinations in PDF readers that display link borders.

## Compile

Run these PowerShell commands from this directory with Tectonic installed. On the first build Tectonic may need network access to populate its TeX bundle cache.

```powershell
tectonic main.tex
if ($LASTEXITCODE -ne 0) { throw 'Tectonic did not finish.' }
Copy-Item -LiteralPath 'main.pdf' -Destination 'HateXplain_Lab03_report.pdf' -Force
```

With a populated cache, use `tectonic --only-cached main.tex`. The repository [README](../README.md) gives the data and table-rebuild commands. For this edition, the experimental tables, plots and masked examples are unchanged from the experiment records. To regenerate the TeX tables and numeric macros after rebuilding the results, run `python scripts/report_tables.py` from the repository root. Appendix B provides the assignment map below.

## Where the report answers the assignment

Sections of the compiled PDF; Table B1 of the PDF (Appendix B) holds the same map.

| Assignment item | Section |
|---|---|
| 3.1 Problem, learning setting, why ML; the paper (title, authors, year, venue, DOI); why it was chosen | I |
| 3.2.1 Problem and proposed method | III-A |
| 3.2.2 Related work and the paper's baselines | II, III-B |
| 3.2.3 Model, theory, objective, equations, inputs and outputs | III-C |
| 3.2.4 Evaluation metrics, meaning and why they fit | III-D |
| 3.2.5 Datasets, protocol, hyperparameters, environment of the paper | III-E |
| 3.2.6 Results, comparisons, strengths, limitations, open problems | III-F |
| 3.3.1 Implementation (reimplementation, reused code, differences from the paper) | V, V-F |
| 3.3.2 Code understanding: flow, modules, data and I/O, models and parameters, training and inference, outputs | V-A to V-F |
| 3.3.3 Evaluation protocol, splits and leakage, metrics and their implementation, examples, strengths, errors | VI-A, VI-B, VII-F, VII-G |
| 3.3.4 Reproduction of a key result; a new dataset (source, preparation, adaptation, "not directly equivalent") | VII-A to VII-C, VII-D |
| 3.3.5 Framework, dependencies, hyperparameters, seeds, environment, how to run | VI-C, VI-D, Appendix A |
| 3.4 Option 2, items 1 to 3: limitation, hypothesis and rationale, implementation | IV (IV-A to IV-C) |
| 3.4 Option 2, item 4: comparison with repeated seeds, in tables and figures | IV-D (design), VII-E1 (results) |
| 3.4 Option 2, items 5 and 6: results and explanation, trade-offs, remaining weaknesses, next experiments | VII-E1, VII-E2 |
| Representative examples, error analysis, limitations | VII-F, VII-G, VII-H |
| Member responsibilities, individual assessments and tool use | “Team Responsibilities and Tool Use”, after VIII |
| Report structure of the assignment (Section 4): Abstract, Introduction, Related Work, Proposed Model/Method, Experimental Setup, Results and Discussion, Conclusion, References | Abstract, I, II, IV (the paper's method: III; the implementation: V), VI, VII, VIII, References |
