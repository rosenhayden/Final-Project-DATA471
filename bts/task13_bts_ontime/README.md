# task13_bts_ontime

BTS Reporting Carrier On-Time Performance: predict whether a flight **arrives more than 15 minutes late** (the DOT definition of a delayed flight) for non-cancelled, non-diverted flights **arriving at SEA or BLI from Dec 2025 through Feb 2026** (winter slice). Scored with F1 on the delayed class. `.X` holds schedule features: calendar, scheduled departure/arrival time (local, hhmm as BTS publishes it: 2150 = 9:50 pm), scheduled duration, distance, airline, origin and destination (one-hot, `column=CODE`). day_of_week: 1 = Monday.

**Aircraft legs.** Each `.txt` line gives the flight's join keys (`FlightDate | Tail_Number | Origin | CRSDepTime`). `legs.csv` (shared by all splits) lists every US flight leg flown that day by those aircraft, with scheduled times and, for legs before the aircraft's first task flight of the day, actual departure and arrival delays. Delays propagate (a late inbound aircraft leaves late), so chaining a flight to its aircraft's earlier legs is the main source of signal beyond the schedule. Delays (and cancellations) of a task flight and every later leg that day are blank. **Rule:** use a leg's actual delay only for flights that depart after that leg is scheduled to arrive; using later legs, including other aircraft's, uses information from after takeoff.

Random 70/20/10 split by **whole days** (90 days: 63 train, 18 dev, 9 test; seed 471), so every flight of a given day is in one split and the dev/test days are spread over the season; row shares follow daily volume. Train holds the remaining days.

| Split | Days | Dates |
| --- | --- | --- |
| dev | 18 | Dec 06, Dec 09, Dec 13, Dec 23, Dec 26, Dec 28, Dec 30, Jan 02, Jan 04, Jan 12, Jan 16, Jan 25, Jan 31, Feb 03, Feb 05, Feb 11, Feb 16, Feb 18 |

| Split | Rows | Share |
| --- | --- | --- |
| train | 24934 | 69.5% |
| dev | 7224 | 20.2% |

| Class | train | dev |
| --- | --- | --- |
| 0 = on time (<= 15 min late) | 79.6% | 80.8% |
| 1 = delayed (> 15 min late) | 20.4% | 19.2% |

**Files:** `{train,dev}.X` and `.CT`. `feature_names.txt` names each `.X` column; `classes.txt` maps label ids to class names.

This package holds the train and dev splits. Test inputs are released separately; see the course schedule.
