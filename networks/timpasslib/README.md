# TimPassLib instances (small ones)

Source: https://timpasslib.aalto.fi (LinTim, FOR2083, Deutsche Bahn open data).
Cite: P. Schiewe, M. Goerigk, N. Lindner, *Introducing TimPassLib – A library for
integrated periodic timetabling and passenger routing*, Oper. Res. Forum 4, 64 (2023).

Each folder: `Config.csv`, `Events.csv`, `Activities.csv`, `OD.csv` (format: https://timpasslib.aalto.fi/format.html).
Times are in minutes; the period is in `Config.csv`.

TimPassLib routes passengers and builds the timetable together. `pesptt/timpasslib.py` turns an
instance into a fixed-route PESP: every OD demand is routed once on a shortest path (lower bounds +
change penalty), and an activity's weight is the number of passengers on it. Objectives are
therefore **not** comparable with the TimPassLib published solutions.

```bash
python3 -m pesptt.timpasslib                 # all instances, 300 s each
python3 -m pesptt.timpasslib toy Hamburg --time 60
```

HiGHS, 180 s per instance:

| instance | period | events | activities | result |
|---|---|---|---|---|
| toy | 60 | 32 | 44 | optimal, 0.1 s |
| toy_2 | 60 | 156 | 1088 | optimal, 19 s |
| Hamburg (S-Bahn) | 10 | 508 | 823 | optimal, 67 s |
| grid | 60 | 392 | 2382 | feasible, gap 77 % |
| regional | 60 | 412 | 1520 | feasible, gap 80 % |
| metro | 150 | 964 | 3240 | feasible, gap 99.8 % |

Activity types: `drive`, `wait`, `change` (transfer), `sync` (regular spacing of the runs of a line
running more than once per period), `headway` (Hamburg).
