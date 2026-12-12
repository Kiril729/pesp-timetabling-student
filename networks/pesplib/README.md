# PESPlib instances

Downloaded on 2026-12-11 from TimPassLib (https://timpasslib.aalto.fi/pesplib.html).
The original PESPlib site (num.math.uni-goettingen.de) no longer resolves.

- `instances/`: set-01 (R1L1 to R4L4, railway), set-02 (BL1 to BL4), set-03 (R1L1v, R4L4v).
- `best_solutions/`: the best known solution per instance, as listed on 2026-12-11. The file name gives its objective.
- **Format:** an instance line is `N; O; T; L; U; W` (activity, from event, to event, lower bound, upper bound, weight). A solution line is `N; D` (activity, duration). The period is 60 for every instance.
- **Objective:** the sum of W·(D − L).

`python3 pesplib.py` recomputes every best known objective and writes `instances_overview.csv`. All 22 match the published values. The BL files omit some weight-0 activities; their durations are derived from the event times.

Instances are based on LinTim. Cite M. Goerigk, A. Schöbel, *Improving the Modulo Simplex Algorithm for Large-Scale Periodic Timetabling*, Computers & OR 40(5), 2013. Further citations are on the source page.
