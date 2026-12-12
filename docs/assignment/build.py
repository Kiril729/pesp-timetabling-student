"""Build the assignment PDF:  python3 docs/assignment/build.py  ->  docs/assignment/assignment.pdf"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak,
                                Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

FONTS = Path("/usr/share/fonts/truetype/dejavu")
for name, f in [("DejaVuSans", "DejaVuSans.ttf"), ("DejaVuSans-Bold", "DejaVuSans-Bold.ttf"),
                ("DejaVuSansMono", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONTS / f)))
pdfmetrics.registerFontFamily("DejaVuSans", normal="DejaVuSans", bold="DejaVuSans-Bold",
                              italic="DejaVuSans", boldItalic="DejaVuSans-Bold")

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

CHAIR = "Chair of Railway Operations, TU Dresden"
CONTACT = "nikola.besinovic@tu-dresden.de"
TITLE = "Railway timetabling assignment"
SUBTITLE = "Periodic timetable design for the corridor Den Haag Centraal – Gouda – Utrecht"
BLUE, GREY = "#257de0", "#3d3d3d"


# ---------------------------------------------------------------- figure
def corridor_figure(path: Path):
    st = pd.read_csv(REPO / "networks/den_haag_utrecht/stations.csv")
    km = dict(zip(st.station_abbr, st.km))
    fig, ax = plt.subplots(figsize=(9, 2.6), dpi=200)
    lines = [("IC 1700 / 1701, IC 2000 / 2001", "Gvc", "Ut", BLUE, 0.55),
             ("S 9800 / 9801", "Gvc", "Ut", GREY, 0.0),
             ("S 19800 / 19801", "Gvc", "Gdg", GREY, -0.55)]
    for label, a, b, c, y in lines:
        ax.plot([km[a], km[b]], [y, y], color=c, lw=3, solid_capstyle="round", zorder=1)
        ax.text(km[b] + 1.2 if b == "Ut" else km[b] + 1.2, y, label, va="center",
                fontsize=8, color=c)
    ic_stops = {"Gvc", "Gd", "Ut"}
    for s, x in km.items():
        ax.plot([x, x], [-0.75, 0.75], color="#d0d0d0", lw=0.8, zorder=0)
        for label, a, b, c, y in lines:
            if km[a] <= x <= km[b] and (c == GREY or s in ic_stops):
                ax.scatter([x], [y], s=28, color="white", edgecolor=c, lw=1.5, zorder=2)
        up = s in ("Ztmo", "Gdg", "Utt")
        ax.text(x, 1.0 + (0.3 if up else 0), s, ha="center", va="bottom", fontsize=8,
                fontweight="bold")
        ax.text(x, -0.95, f"{x:.0f}", ha="center", va="top", fontsize=6.5, color="#777")
    ax.text(-1, -0.95, "km", ha="right", va="top", fontsize=6.5, color="#777")
    ax.set_xlim(-3, 80)
    ax.set_ylim(-1.3, 1.7)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- styles
ss = getSampleStyleSheet()
base = ParagraphStyle("base", parent=ss["Normal"], fontName="DejaVuSans", fontSize=10,
                      leading=14, spaceAfter=5, alignment=TA_LEFT)
small = ParagraphStyle("small", parent=base, fontSize=8.5, leading=11, textColor="#555555")
h1 = ParagraphStyle("h1", parent=base, fontName="DejaVuSans-Bold", fontSize=13, leading=17,
                    spaceBefore=10, spaceAfter=6, textColor="#0e3d7e")
h2 = ParagraphStyle("h2", parent=base, fontName="DejaVuSans-Bold", fontSize=10.5, leading=14,
                    spaceBefore=6, spaceAfter=3)
code = ParagraphStyle("code", parent=base, fontName="DejaVuSansMono", fontSize=8.3, leading=10.5,
                      backColor="#f4f6f9", borderPadding=5, leftIndent=4, rightIndent=4,
                      spaceBefore=3, spaceAfter=8)


def P(t, st=base):
    return Paragraph(t, st)


def bullets(items, st=base):
    return ListFlowable([ListItem(P(i, st), leftIndent=12) for i in items],
                        bulletType="bullet", start="•", leftIndent=12, bulletFontSize=8)


def task(label, text):
    t = Table([[P(f"<b>{label}</b>"), P(text)]], colWidths=[10 * mm, 155 * mm])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t


cell = ParagraphStyle("cell", parent=base, fontSize=8.8, leading=11, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="DejaVuSans-Bold")


def table(rows, widths, header=True):
    rows = [[P(str(c), cellb if (header and r == 0) else cell) for c in row]
            for r, row in enumerate(rows)]
    t = Table(rows, colWidths=[w * mm for w in widths], hAlign="LEFT")
    style = [("FONT", (0, 0), (-1, -1), "DejaVuSans", 8.8),
             ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#0e3d7e")),
             ("LINEBELOW", (0, -1), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
             ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if header:
        style.append(("FONT", (0, 0), (-1, 0), "DejaVuSans-Bold", 8.8))
    t.setStyle(TableStyle(style))
    return t


def page_decor(canvas, doc):
    canvas.saveState()
    canvas.setFont("DejaVuSans", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(20 * mm, 12 * mm, f"{CHAIR} – {TITLE}")
    canvas.drawRightString(190 * mm, 12 * mm, f"{doc.page}")
    canvas.restoreState()


# ---------------------------------------------------------------- content
def story(fig: Path):
    s = []
    s += [P(CHAIR, ParagraphStyle("c", parent=small, fontSize=9)),
          P(TITLE, ParagraphStyle("t", parent=h1, fontSize=20, leading=24, spaceBefore=4,
                                  textColor="black")),
          P(SUBTITLE, ParagraphStyle("st", parent=base, fontSize=11.5, leading=15,
                                     textColor="#333333")),
          P(f"Contact: {CONTACT}", small), Spacer(1, 6)]

    s += [P("Introduction", h1),
          P("This assignment shows how a periodic railway timetable is designed with an "
            "optimisation model, and how design choices (supplements, regularity, connections) "
            "affect the efficiency and the robustness of the timetable. You will build a "
            "timetable for the corridor Den Haag Centraal – Gouda – Utrecht in the Netherlands, "
            "change constraints and objectives, and compare the resulting timetables."),
          P("Work in groups of two. Answer the questions in a short report (PDF), one per group. "
            "Quantify your answers wherever possible and support them with tables and figures "
            "produced by the software (time-distance diagrams, supplement tables, delay plots).")]

    s += [P("Software", h1),
          P("The model is written in Python and solved with the open-source MIP solver "
            "<b>HiGHS</b>; no licence or installation is needed. Work in the Jupyter notebook "
            "<font face='DejaVuSansMono'>notebooks/assignment.ipynb</font>, preferably in Google Colab "
            "(link on the course page). The first cell downloads the code and installs HiGHS. "
            "You can also run it locally (Python 3.10 or newer):"),
          Preformatted("git clone <repository URL from the course page>\n"
                       "pip install -r requirements.txt\n"
                       "python3 run.py configs/q1a.toml", code),
          P("Every experiment is described by a small configuration file (TOML) in "
            "<font face='DejaVuSansMono'>configs/</font>. A file lists only what differs from the file it "
            "extends; <font face='DejaVuSansMono'>configs/base.toml</font> holds all defaults with "
            "comments. Each run writes its results to <font face='DejaVuSansMono'>out/&lt;name&gt;/</font>: "
            "the timetable (event times and process durations), a summary with supplements, the "
            "time-distance diagram and the delay plots.")]

    s += [P("Line plan and network", h1),
          Image(str(fig), width=170 * mm, height=170 * mm * 2.6 / 9),
          P("Figure 1. Corridor Den Haag Centraal (Gvc) – Utrecht Centraal (Ut) with stops per "
            "line (distances approximate).", small), Spacer(1, 4),
          KeepTogether([table([["Type", "Line", "Route", "Trains per hour"],
                 ["Intercity", "IC 1700", "Utrecht – Den Haag Centraal", "2"],
                 ["Intercity", "IC 1701", "Den Haag Centraal – Utrecht", "2"],
                 ["Intercity", "IC 2000", "Utrecht – Den Haag Centraal", "2"],
                 ["Intercity", "IC 2001", "Den Haag Centraal – Utrecht", "2"],
                 ["Sprinter", "S 9800", "Utrecht – Den Haag Centraal", "2"],
                 ["Sprinter", "S 9801", "Den Haag Centraal – Utrecht", "2"],
                 ["Sprinter", "S 19800", "Gouda Goverwelle – Den Haag Centraal", "2"],
                 ["Sprinter", "S 19801", "Den Haag Centraal – Gouda Goverwelle", "2"]],
                [25, 25, 75, 30])]),
          Spacer(1, 6),
          P("Every line runs twice per hour, so the timetable repeats every 30 minutes: the "
            "<b>period is T = 1800 s</b> and each line has one train per period. All times in "
            "the model are in seconds. The line plan is given as an event-activity network: "
            "<font face='DejaVuSansMono'>events.csv</font> (departures and arrivals) and "
            "<font face='DejaVuSansMono'>processes.csv</font> (running, dwell, pass-through, headway and "
            "turnaround processes) in <font face='DejaVuSansMono'>networks/den_haag_utrecht/</font>; see "
            "the Appendix.")]

    s += [P("Timetabling model (PESP)", h1),
          P("The Periodic Event Scheduling Problem assigns every event <i>i</i> a time "
            "π<sub>i</sub> in [0, T−1]. Every process (i, j) has a lower bound l<sub>ij</sub> and "
            "an upper bound u<sub>ij</sub> on its duration; the integer k<sub>ij</sub> accounts "
            "for crossing the end of the period:"),
          P("minimise  Σ w<sub>ij</sub> (π<sub>j</sub> − π<sub>i</sub> + k<sub>ij</sub>T − "
            "l<sub>ij</sub>)<br/>subject to  l<sub>ij</sub> ≤ π<sub>j</sub> − π<sub>i</sub> + "
            "k<sub>ij</sub>T ≤ u<sub>ij</sub>,   k<sub>ij</sub> integer.",
            ParagraphStyle("f", parent=base, leftIndent=18, leading=19, spaceBefore=2,
                           spaceAfter=7)),
          P("The weights w<sub>ij</sub> are set per process type in "
            "<font face='DejaVuSansMono'>[weights]</font>: run, dwell, connection, turnaround, infra "
            "(headway) and sync. The objective therefore measures the weighted time added on top "
            "of the lower bounds."),
          P("Design parameters", h2),
          bullets(["<font face='DejaVuSansMono'>min_rt_supp</font>, <font face='DejaVuSansMono'>max_rt_supp</font> "
                   "(%): minimum and maximum running time supplement on top of the technical "
                   "running time. The minimum supplement is always scheduled; the lower bound of a "
                   "run is technical time × (1 + min_rt_supp/100).",
                   "<font face='DejaVuSansMono'>max_dwell_buffer</font> (s): maximum time added to the "
                   "minimum dwell time.",
                   "Headways are 120 s between departures and 180 s between arrivals on the same "
                   "track section."]),
          P("The output reports the objective value, the status (optimal / infeasible), the "
            "computation time, and the supplements per process type relative to the "
            "<b>technical minimum</b> times (column <font face='DejaVuSansMono'>techdur</font>).")]

    s += [P("Robustness evaluation", h1),
          P("Robustness is the ability of a timetable to absorb small disturbances. The timetable "
            "is rolled out over H = 4 periods and tested against 10 disturbance scenarios in "
            "which running and pass-through processes receive random primary delays "
            "(exponential, mean 5 s). Delays propagate through the network as far as the "
            "scheduled slack cannot absorb them. <b>RobustCost</b> is the mean total delay over "
            "all events per period, averaged over the scenarios. It is a relative measure: use it "
            "to compare timetables with each other.")]

    s += [PageBreak(), P("Questions", h1),
          P("Unless stated otherwise use min_rt_supp = 5 %, max_rt_supp = 20 % and "
            "max_dwell_buffer = 120 s (the defaults in base.toml). In every question report the "
            "time supplements relative to the technical minimum process times.", small)]

    s += [P("1. Designing a timetable", h2),
          task("a", "Set the weights so that the model minimises all passenger-related process "
                    "times (maximum efficiency) and compute a timetable "
                    "(<font face='DejaVuSansMono'>configs/q1a.toml</font>). Show the time-distance "
                    "diagram and report the total time supplements."),
          task("b", "Determine the time intervals between consecutive departures of the two "
                    "Intercity lines in each direction. Are the Intercities evenly spread over "
                    "the period?"),
          task("c", "Add regularity constraints (process type <font face='DejaVuSansMono'>sync</font>) "
                    "so that Intercities and Sprinters run every 15 minutes: between IC 1700 and "
                    "IC 2000 at their origin Ut, between IC 1701 and IC 2001 at Gvc, between "
                    "S 9800 and S 19800 at Gd, and between S 9801 and S 19801 at Gvc. Report the "
                    "constraints you added (events and bounds)."),
          task("d", "Solve again and compare with 1a. How do the supplements change? Assuming that "
                    "passengers arrive at stations at random, independently of the timetable, how "
                    "do the two timetables differ for passengers?")]

    s += [P("2. Timetable efficiency", h2),
          task("a", "For the timetable of 1c, compute the total time supplement per train line. "
                    "Which line has the largest and which the smallest supplement? Give both "
                    "seconds and percentage of the technical travel time."),
          task("b", "Propose another indicator of timetable efficiency, define it precisely, and "
                    "evaluate the timetables of 1a and 1c with it.")]

    s += [P("3. Passenger connections", h2),
          P("Start from the timetable of 1c.", small),
          task("a", "A passenger travels from Gvc to Gouda Goverwelle (Gdg) by taking IC 1701 to "
                    "Gd and transferring there to S 19801. What is the transfer time?"),
          task("b", "Add a connection (process type <font face='DejaVuSansMono'>connection</font>) from "
                    "IC 1701 to S 19801 at Gd with a transfer time between 60 s and 500 s. Which "
                    "two events do you link? Solve again: does the transfer time change, and what "
                    "else changes in the timetable?"),
          task("c", "The operator wants a faster journey Gvc – Gdg via the Intercity and a transfer "
                    "at Gd; the order of the trains may change. Adjust process bounds (and, if "
                    "needed, weights) so that IC 1701 overtakes S 19801 at Gd. List every process "
                    "you changed with its new minimum and maximum, report the new dwell and "
                    "transfer times, and show the time-distance diagram.")]

    s += [P("4. Timetable robustness", h2),
          P("Use the timetable of 1c.", small),
          task("a", "Evaluate the robustness of the timetable. Report RobustCost and identify, "
                    "with the delay plots, the lines and stations where delays accumulate."),
          task("b", "Analyse the trade-off between efficiency and robustness: vary the minimum "
                    "running time supplement (e.g. 0–10 %) and the maximum running time supplement "
                    "(e.g. 5–30 %). Show how total supplement and RobustCost change, and explain "
                    "the combinations for which no timetable exists."),
          task("c", "Optimal timetables are often not unique. Solve 1c with different solver "
                    "seeds and with a tie-breaking rule "
                    "(<font face='DejaVuSansMono'>solver.tie_break</font>). How much does RobustCost "
                    "vary between timetables with the same objective value? What does this mean "
                    "for the use of the objective as a design criterion?")]

    s += [P("Advanced questions", h1),
          P("Questions 5–8 go beyond the base design and connect timetabling to capacity, "
            "buffer allocation, signalling and mixed traffic. Use the timetable of 1c as the "
            "starting point unless stated otherwise.", small)]

    s += [P("5. Capacity by timetable compression", h2),
          task("a", "The capacity occupation of a line can be estimated by compressing the "
                    "timetable: find the smallest period T<sub>min</sub> for which the line plan "
                    "(one train per line per period, model of 1a) is still feasible. Run a sweep "
                    "over <font face='DejaVuSansMono'>timetable.T</font> and determine "
                    "T<sub>min</sub> to within 30 s. Report the capacity occupation "
                    "T<sub>min</sub> / 1800."),
          task("b", "Which processes are binding at T<sub>min</sub>? Identify the bottleneck "
                    "(station, section or type of process) using the timetable at the smallest "
                    "feasible T. Compare the occupation with the UIC 406 guideline values for "
                    "mixed-traffic lines and discuss whether the corridor could take more trains."),
          task("c", "How do the supplements change as T approaches T<sub>min</sub>? Why does the "
                    "model need <i>more</i> supplement when the period gets shorter?")]

    s += [P("6. Targeted buffers", h2),
          task("a", "Use the delay plots of 4a to find the runs where delays build up. Add "
                    "running time to a few of those runs only (with "
                    "<font face='DejaVuSansMono'>[[overrides]]</font>), in total about the amount "
                    "that a uniform increase of the minimum running time supplement by 2 "
                    "percentage points adds over all runs."),
          task("b", "Compare three timetables: 1c, 1c with the uniform increase, and 1c with "
                    "your targeted buffers. Report RobustCost and the total supplement, and the "
                    "reduction in RobustCost per second of added supplement."),
          task("c", "Are delays mainly caused on a train itself or passed on from other trains "
                    "(knock-on delays via headways)? What does this mean for where buffers "
                    "should be placed?")]

    s += [P("7. ETCS: shorter headways", h2),
          P("With ETCS Level 2 the block sections can be shorter. Assume minimum headways of "
            "90 s between departures and 120 s between arrivals "
            "(<font face='DejaVuSansMono'>timetable.headway_dep</font>, "
            "<font face='DejaVuSansMono'>timetable.headway_arr</font>).", small),
          task("a", "Repeat question 5a with the new headways. How much capacity is gained?"),
          task("b", "Solve 1c with the new headways and evaluate robustness. Does the timetable "
                    "become more robust? Explain the result, taking into account that many "
                    "optimal timetables exist (question 4c) and that the objective does not "
                    "value headway buffers."),
          task("c", "Use the extra capacity in two different ways: (i) keep the train order and "
                    "spread the headway buffer (tie-breaking "
                    "<font face='DejaVuSansMono'>headway_buffer</font>), (ii) use it to reduce "
                    "supplements. Which would you recommend to the infrastructure manager?")]

    s += [KeepTogether([P("8. A freight path", h2),
          P("A freight train enters the corridor at Gouda from Rotterdam and runs non-stop to "
            "Utrecht once every 30 minutes. Add it with a "
            "<font face='DejaVuSansMono'>[[trains]]</font> entry (see the Appendix); headways to "
            "all other trains are generated automatically.", small),
          KeepTogether([table([["Section", "Gd–Gdg", "Gdg–Wd", "Wd–Vtn", "Vtn–Utt", "Utt–Ut"],
                               ["Technical running time (s)", "166", "605", "362", "117", "344"]],
                              [45, 23, 23, 23, 23, 23])]), Spacer(1, 4)]),
          task("a", "Is the timetable of 1c (with regularity) still feasible with the freight "
                    "path? Show the time-distance diagram. Where does the freight train fit "
                    "between the passenger trains?"),
          task("b", "What does the freight path cost? Compare objective, supplements and "
                    "RobustCost with 1c. Which passenger trains are affected most?"),
          task("c", "How many freight paths per 30 minutes fit at most? Add a second (and third) "
                    "freight train and find the limit. Relate the answer to question 5."),
          task("d", "Freight trains are often late. Discuss how you would protect the passenger "
                    "service against a late freight train (e.g. where to place buffers, or which "
                    "path to offer).")]

    s += [P("Report", h2),
          bullets(["At most 15 pages plus appendices; one PDF per group.",
                   "For every question: the configuration used (changed parameters or the TOML "
                   "file), the key numbers, and a figure where it helps.",
                   "Explain <i>why</i> results change, not only <i>that</i> they change."])]

    s += [PageBreak(), P("Appendix A. Input data", h1),
          P("events.csv", h2),
          table([["Column", "Meaning"],
                 ["event_id", "unique number of the event"],
                 ["line_id", "train line, e.g. IC1701"],
                 ["hourlyrunno", "run of the line within the period (1 here)"],
                 ["direction", "1 = Gvc → Ut, 2 = Ut → Gvc"],
                 ["segmentno", "number of the section along the line"],
                 ["station_abbr", "station where the event takes place"],
                 ["farstation_abbr", "the other end of the section"],
                 ["event_type", "0-dep (departure), 1-depthru (pass, departure side), "
                                "2-arrthru (pass, arrival side), 3-arr (arrival)"],
                 ["time", "event time in the given timetable (not used by the model)"]],
                [32, 133]),
          P("processes.csv", h2),
          table([["Column", "Meaning"],
                 ["from_event_id, to_event_id", "start and end event of the process"],
                 ["mindur", "technical minimum duration (s)"],
                 ["maxdur", "maximum duration (s); empty = set from the design parameters"],
                 ["process_type", "run, dwell, thru (passing a station), infra (headway), "
                                  "turnaround, and added by you: sync, connection"]],
                [45, 120]),
          P("Adding and changing processes", h2),
          P("Processes are added or changed in the configuration file, not in the CSV files. "
            "Events are named by line, station and event type:"),
          Preformatted('[[constraints]]                  # add a process\n'
                       'type = "sync"                    # or "connection"\n'
                       'from = { line = "IC1700", station = "Ut", event = "0-dep" }\n'
                       'to   = { line = "IC2000", station = "Ut", event = "0-dep" }\n'
                       'min  = ...\n'
                       'max  = ...\n\n'
                       '[[overrides]]                    # change the bounds of an existing process\n'
                       'from = { line = "...", station = "...", event = "..." }\n'
                       'to   = { line = "...", station = "...", event = "..." }\n'
                       'min  = ...\n'
                       'max  = ...', code),
          P("A whole train is added with <font face='DejaVuSansMono'>[[trains]]</font>; its running "
            "and pass-through processes and the headways to all other trains on the same track "
            "sections are generated (headways: same station, same neighbouring station, both "
            "departures or both arrivals):"),
          Preformatted('[[trains]]\n'
                       'line  = "F1"                     # F... is drawn as freight\n'
                       'route = ["Gd", "Gdg", "Wd", "Vtn", "Utt", "Ut"]\n'
                       'run   = [...]                    # technical running time per section (s)\n'
                       '# stops = { Wd = 60 }            # optional stops with minimum dwell (s)\n\n'
                       '[timetable]\n'
                       'headway_dep = 90                 # 0 = data (120 s)\n'
                       'headway_arr = 120                # 0 = data (180 s)', code),
          P("Every added or changed process is printed and saved in "
            "<font face='DejaVuSansMono'>network_edits.csv</font>. A parameter can also be changed for a "
            "single run: <font face='DejaVuSansMono'>python3 run.py configs/q1a.toml --set "
            "timetable.min_rt_supp=3</font>. A <font face='DejaVuSansMono'>[sweep]</font> table runs a "
            "grid of parameter values and collects the results in "
            "<font face='DejaVuSansMono'>sweep.csv</font>."),
          P("Appendix B. Further exploration (optional)", h1),
          P("The repository also contains other networks and benchmark instances (folder "
            "<font face='DejaVuSansMono'>networks/</font>: PESPlib and TimPassLib). They are not part of "
            "the assignment, but you are welcome to explore them after the course.")]
    return s


def main():
    fig = HERE / "corridor.png"
    corridor_figure(fig)
    out = HERE / "assignment.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=22 * mm, rightMargin=22 * mm,
                            topMargin=18 * mm, bottomMargin=20 * mm, title=TITLE,
                            author=CHAIR, subject=SUBTITLE)
    doc.build(story(fig), onFirstPage=page_decor, onLaterPages=page_decor)
    print(out)


if __name__ == "__main__":
    main()
