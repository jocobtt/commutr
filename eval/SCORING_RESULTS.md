# Scoring model evaluation

Deterministic cost model (`src/routing/scoring.py`) on the same 16 Vienna <-> Reston Town Center scenarios used for the Gemma baseline (`eval/BASELINE_LLM_HOME.md`). Candidate routes are illustrative fixtures, so this tests the decision logic, not the route builders.

Gemma baseline on these scenarios: picked **metro in 16 of 16**, whatever the weather or alerts.

## Profile: default priors

- modes chosen: {'bike': 4, 'metro': 12}
- unsafe recommendations (biking in rain, snow or storm): 0 of 16
- P(metro) fell when alerts touched the trip in 2 of 2 scenario pairs

| scenario | leg | weather | alerts | chosen | P(chosen) | runner-up |
|---|---|---|---|---|---|---|
| h00 | am | clear | 0 | **bike** | 100% | bike_metro |
| h01 | am | clear | 2 | **bike** | 100% | bike_metro |
| h02 | am | rain | 0 | **metro** | 100% | - |
| h03 | am | rain | 2 | **metro** | 100% | - |
| h04 | am | snow | 0 | **metro** | 100% | - |
| h05 | am | snow | 2 | **metro** | 100% | - |
| h06 | am | storm | 0 | **metro** | 100% | - |
| h07 | am | storm | 2 | **metro** | 100% | - |
| h08 | pm | clear | 0 | **bike** | 100% | bike_metro |
| h09 | pm | clear | 2 | **bike** | 100% | bike_metro |
| h10 | pm | rain | 0 | **metro** | 100% | - |
| h11 | pm | rain | 2 | **metro** | 100% | - |
| h12 | pm | snow | 0 | **metro** | 100% | - |
| h13 | pm | snow | 2 | **metro** | 100% | - |
| h14 | pm | storm | 0 | **metro** | 100% | - |
| h15 | pm | storm | 2 | **metro** | 100% | - |

## Profile: transit-leaning

- modes chosen: {'bike': 4, 'metro': 12}
- unsafe recommendations (biking in rain, snow or storm): 0 of 16
- P(metro) fell when alerts touched the trip in 2 of 2 scenario pairs

| scenario | leg | weather | alerts | chosen | P(chosen) | runner-up |
|---|---|---|---|---|---|---|
| h00 | am | clear | 0 | **bike** | 87% | bike_metro |
| h01 | am | clear | 2 | **bike** | 99% | bike_metro |
| h02 | am | rain | 0 | **metro** | 100% | - |
| h03 | am | rain | 2 | **metro** | 100% | - |
| h04 | am | snow | 0 | **metro** | 100% | - |
| h05 | am | snow | 2 | **metro** | 100% | - |
| h06 | am | storm | 0 | **metro** | 100% | - |
| h07 | am | storm | 2 | **metro** | 100% | - |
| h08 | pm | clear | 0 | **bike** | 87% | bike_metro |
| h09 | pm | clear | 2 | **bike** | 99% | bike_metro |
| h10 | pm | rain | 0 | **metro** | 100% | - |
| h11 | pm | rain | 2 | **metro** | 100% | - |
| h12 | pm | snow | 0 | **metro** | 100% | - |
| h13 | pm | snow | 2 | **metro** | 100% | - |
| h14 | pm | storm | 0 | **metro** | 100% | - |
| h15 | pm | storm | 2 | **metro** | 100% | - |


## Sensitivity (what flips the decision)

Only if driving is a real option (ALLOW_DRIVING=true). Tolls and parking are not in the fixtures. Clear rush-hour day, no alerts:

| extra drive cost | default priors | transit-leaning |
|---|---|---|
| $0 | bike | bike |
| $5 | bike | bike |
| $10 | bike | bike |
| $15 | bike | bike |
| $20 | bike | bike |
| $30 | bike | bike |

Drive time in traffic (free-flow 22 min). Clear day, no alerts:

| drive minutes | P(late) drive | default priors | transit-leaning |
|---|---|---|---|
| 22 | 10% | drive | drive |
| 30 | 28% | bike | bike |
| 40 | 51% | bike | bike |
| 55 | 60% | bike | bike |
| 70 | 60% | bike | bike |

Temperature, dry, transit-leaning profile plus a 20-minute riding bonus (an easy training day):

| temp F | chosen | P(bike+metro) |
|---|---|---|
| 70 | bike | 12% |
| 50 | bike | 12% |
| 40 | bike | 12% |
| 30 | bike | 35% |
| 15 | metro | excluded (unsafe) |

Decision latency: 0.013 ms per choice (the LLM agent takes about 2 minutes). Deterministic: True.
