# Turning movement estimation at uncounted intersections

Core code for the paper *How Much Measurement Is Enough? Valuing Short Counts and Detectors for Turning
Movement Estimation at Uncounted Intersections*. It estimates the 15-min left, through and right volumes of an
intersection from increasing amounts of measurement and scores the two-phase signal plans that follow.

| Rung | Measurement at the intersection | Module |
|---|---|---|
| T0 | none: map attributes and calendar | `coldstart/factor.py`, `coldstart/baselines.py` |
| T1 | one short count | `coldstart/counts.py`, `factor.calibrate` |
| A | live approach totals from detectors | `coldstart/detectors.py` |
| A+T1 | both | `detectors.count_ratios` |
| T2 | a count and live neighboring counters | `coldstart/neighbors.py` |

The factorized model writes a volume as daily level x quarter-hour shape x movement split. The level and the split
are predicted from map attributes with boosted trees, and a count corrects both.

`coldstart/features.py` builds the map attributes from an OpenStreetMap extract, `coldstart/folds.py` the spatially
blocked folds, `coldstart/metrics.py` the errors, and `coldstart/timing.py` the signal plans and their Webster delay.

## Install

Python 3.10 or later.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests
```

## Reproduce the in-Toronto results

1. Download `tmc_raw_data_2010_2019.csv`, `tmc_raw_data_2020_2029.csv` and `tmc_summary_data.csv` from
   [Traffic Volumes - Multimodal Intersection Turning Movement Counts](https://open.toronto.ca/dataset/traffic-volumes-at-intersections-for-all-modes/)
   into one folder.
2. Run

```bash
python run_toronto.py --counts FOLDER --baselines --signals
```

This trains the 105 models (7 half-years, 5 folds, 3 seeds) in about 12 minutes on 24 threads with `--workers 8`, and
prints the in-Toronto column of the paper's Toronto table (MAE in vehicles per 15 min per movement, split error in points):

| Method | Intersections | MAE | Split error |
|---|---:|---:|---:|
| T0 regional | 1251 | 29.22 | 10.9 |
| T0 attribute kNN | 1251 | 24.28 | 10.1 |
| T0 boosted trees | 1251 | 21.26 | 9.1 |
| T0 factorized | 1251 | 21.98 | 8.8 |
| A, factorized split | 1251 | 9.59 | 8.8 |
| T1 factorized, one earlier count | 1167 | 12.32 | 4.4 |
| A+T1, count ratios | 1167 | 4.74 | 4.4 |

`--signals` scores the delay-minimizing plans over every complete peak hour. The paper's table of signal settings uses only
the hours that all of its methods share, so its in-Toronto row differs slightly (median delay increase 8.2% instead of 9.0%).

The City updates its files, so a later download can change the numbers slightly.

## Use other data

- Map attributes: `python -m coldstart.features --sites sites.csv --osm city.osm.pbf --centre LAT LON --out features.csv`
  with `site_id`, `lat` and `lon` in `sites.csv`.
- Continuous counters: put their mean day-type profiles in a `data.Panel` and call `factor.predict`; `counts.city_day_index`
  screens the count days, and `detectors.fit_hgb` trains the learned detector split.

## Data

The Kitchener-Waterloo and Milton counts of the paper are not publicly redistributed. The results for these two cities,
the comparisons that need continuous counts, and the corridor simulations are therefore not reproducible from this repository.

- `data/toronto_site_features.csv`: map attributes of 1,257 signalized intersections, derived from OpenStreetMap,
  (c) OpenStreetMap contributors, available under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).
  Coordinates contain information licensed under the
  [Open Government Licence - Toronto](https://open.toronto.ca/open-data-licence/).
- `data/toronto_folds.json`: spatial folds of the 1,251 test intersections for three seeds.

## License

The code is released under the MIT license (`LICENSE`).
