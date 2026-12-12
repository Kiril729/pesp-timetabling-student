# Railway timetabling assignment

**Chair of Railway Operations, TU Dresden.** Contact: nikola.besinovic@tu-dresden.de

Periodic timetable design (PESP) for the corridor Den Haag Centraal – Gouda – Utrecht, in
Python with the open-source solver HiGHS.

- **Assignment:** [`docs/assignment/assignment.pdf`](docs/assignment/assignment.pdf)
- **Notebook:** [`notebooks/assignment.ipynb`](notebooks/assignment.ipynb) –
  [open in Google Colab](https://colab.research.google.com/github/Kiril729/pesp-timetabling-student/blob/main/notebooks/assignment.ipynb)

## Run locally (instead of Colab)

```bash
pip install -r requirements.txt
python3 run.py configs/q1a.toml
python3 run.py configs/q1a.toml --set timetable.min_rt_supp=3
```

Results are written to `out/<name>/`. All settings and their defaults are in
`configs/base.toml`; Appendix A of the assignment explains how to add and change processes.

## What is where

```
configs/          base settings, q1a and templates
networks/         den_haag_utrecht (the assignment network); pesplib and timpasslib
                  (benchmark instances, optional, for exploring after the course)
pesptt/           the model: network, bounds, PESP (HiGHS), delay propagation, plots
notebooks/        the assignment notebook
docs/assignment/  the assignment text
```

## Submission

Upload your report (PDF) and the ZIP made in the last cell of the notebook
(`python3 -m pesptt.submission --help` when working locally).
