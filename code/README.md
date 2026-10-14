# PRC Data Challenge 2026: taxi-out time prediction (team peaceful-bridge)

Code for the team **peaceful-bridge** entry to the [PRC Data Challenge 2026](https://prc-data-challenge-2026.netlify.app/): predicting taxi-out time (off-block to take-off) of departures at ten European airports. Licence: GNU GPL v3 (see `LICENSE`).

## Where to start

* **`final_2026_10_10/`**: the pipeline behind the final submission (January, February, June and July 2026). Its `README.md` describes the method, data sources and licences, verification, and the exact commands.
* The other folders are the research steps it was built from, kept as they were and named by date. The final pipeline imports a few of them unchanged; each script in `final_2026_10_10/` names its origin.

## Method in brief

Each departure is predicted as `p * (schedule gap) + (1 - p) * n`. Here `p` is the probability that the recorded off-block time is a copy of the schedule, a label defect that is common at Rome Fiumicino. `n` is the taxi-out time of an ordinary departure.

Both come from CatBoost models on 227 label-free features: NM flight-plan times, airport traffic and runway queues, METAR weather, aircraft rotation, ADS-B ground tracks (adsb.lol), OPDI ground events, and same-stand arrival context. In-context tabular foundation models (Kumo) and AutoGluon LightGBM-XT refine `n`; a temporal CNN on each aircraft's own ADS-B sequence adds a raw-trajectory estimate.

A post-processing chain then uses facts visible in the data and in EUROCONTROL's published aggregates:

1. rule steps: the NM LOBT +-3606 s join window, Rome's date-shift and copy tails, the LIRF arrival-side NM link, caps, and the monthly airport level where EUROCONTROL's published taxi-out means proved reliable in 2025;
2. a daily reconciliation: EUROCONTROL's daily pre-departure delay equals, per airport and day, the sum of max(0, take-off - schedule - taxi-out), so every airport-day gives one exact equation; an exact Bayesian posterior per day moves the long-delay departures and shares a day effect over the others;
3. a meta-corrector (LightGBM) of the remaining error, trained on the 2025 month-out output of the whole chain, using the day equation's diagnostics, the trajectory estimate and summaries of the ADS-B sequence;
4. a second solve of Rome's day equations with the corrected ordinary departures, and two evidence steps: the NM join window recovered from the arrival record of unmatched flights, and a blend toward the observed ADS-B stand departure;
5. a take-off-time precision rule at Paris CDG: the organisers' times are whole minutes plus a shift of at most 6 s, and the few LFPG departures whose take-off second is off that grid come from another source with a label near the flight-plan time, so their predictions are raised to take-off minus flight-plan time minus a 2025 offset;
6. a level re-assertion at London Heathrow, where EUROCONTROL's published monthly mean equals the label mean to about 2 s and the later layers had drifted 4-20 s above it.

Every model and every fitted constant uses the twelve labelled months of 2025 only; each step was accepted on 2025 months held out. `final_2026_10_10/README.md` gives the evidence per step, the variants that were rejected, and the public-leaderboard history.

## Data

Challenge data (not redistributed here). Open external data: IEM METAR, adsb.lol (ODbL 1.0, "adsb.lol contributors"), OPDI flight events (EUROCONTROL / OpenSky Network), EUROCONTROL monthly taxi-out additional time and EUROCONTROL daily pre-departure delay per airport. Details are in `final_2026_10_10/README.md`.
