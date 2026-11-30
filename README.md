# Does 2D temporal modeling help bus-delay prediction? A reproduction study of ArrivalNet on MBTA data

**Diego Martinez Fuentes, Isabella Quiñones** · AI for Scientific Discovery, UTEP, Fall 2026

## The paper
Li, Wolf & Wang, *ArrivalNet: Predicting City-wide Bus/Tram Arrival Time with Two-dimensional Temporal Variation Modeling* (arXiv:2410.14742).
ArrivalNet folds a 1D sequence of arrival observations into a 2D layout so a vision-style backbone (CNN or Swin) can learn
both short-range and periodic variation. On 125 days of Dresden bus and tram data it reports large gains over ARIMA, LSTM,
Transformer and TCN baselines.

## The result we reproduce
ArrivalNet's headline comparison against an **LSTM** (Tables II and III): on buses, its CNN variant reduces average MAE
from 54.4 s to 35.85 s (**−34%**); on trams from 53.8 s to 34.45 s (**−36%**).
We test the core claim under controlled conditions: *with the same inputs and similar model size, does a 2D representation
predict multi-stop delays better than a 1D LSTM?*

## Repository layout
```
code/
  src/mbta.py            raw MBTA CSVs -> one row per trip per timepoint (one route + direction)
  src/dataset.py         delay matrices, input windows, masking of not-yet-observed values, date split
  src/models.py          LSTM, LSTM-stops (ablation), CNN-2D, FoldCNN (FFT folding), ridge baseline
  src/run_experiment.py  training, evaluation, day-level bootstrap confidence intervals
  src/plots.py           per-route figures;   src/simulate.py  synthetic sanity-check data
  make_figures.py        summary figures for the poster and report
  run_extra.py           follow-up experiments E1-E5;  summarize_extra.py  their tables and figures
  transit_delay_colab.ipynb   the full pipeline as a Colab notebook
data/      how to get the data (raw files are not committed)
results/   route_111/, route_28/ (metrics, CIs, figures), figures_report/, figures_poster/
poster/    poster PDF and LaTeX source
report/    2-page report PDF and LaTeX source
```

## Implementation
- **Data:** MBTA *Bus Arrival Departure Times 2025* (scheduled vs. actual departure at each timepoint), Jan–Jun 2025,
  routes **111** and **28**, Inbound. Delay = actual − scheduled (s). Trips off the route's main timepoint pattern are dropped.
  The terminal timepoint is excluded because schedule slack there makes delays collapse to ~0.
- **Task:** a bus has just reached timepoint *s*; predict its delay at the next 1–4 timepoints.
- **Input (identical for every model):** an 8 × 4 grid of delays (last 8 trips × last 4 timepoints) plus time of day and
  route position. Values not yet observed at prediction time (a previous bus that hasn't reached a stop yet, 1.7–2.2% of cells)
  are masked to avoid leakage.
- **Models:** Persistence (no change), ridge regression, LSTM (grid flattened to a 32-step sequence, 76k params),
  LSTM-stops (ablation: LSTM over the 4 timepoints with 8 trips as features, 79k), CNN-2D (two 3×3 conv layers, 53k).
- **Training:** Adam, MSE loss, early stopping on validation, 3 seeds per network.
- **Split:** chronological by day: Jan 1 – May 6 train, May 7 – Jun 2 validation, **Jun 3 – Jun 30 test** (28 days).
- **Metrics:** MAE and RMSE in seconds, per horizon, peak vs. off-peak; 95% CIs by bootstrapping whole test days.
- **Changes from the paper:** timepoints instead of every stop; two routes instead of a whole city; a compact CNN instead of
  the full ArrivalNet (no FFT period folding, no traffic-signal features); chronological instead of random split.

## Reproduce
```bash
pip install -r code/requirements.txt
cd code
python -m src.mbta /path/to/MBTA-Bus-Arrival-Departure-Times_2025-0{1..6}.csv --routes 111 28 --direction Inbound --outdir ../data
python -m src.run_experiment --data ../data/mbta_111_inbound.csv --drop-last-stop --out ../results/route_111
python -m src.run_experiment --data ../data/mbta_28_inbound.csv  --drop-last-stop --out ../results/route_28
python make_figures.py --style report
```
Or open `code/transit_delay_colab.ipynb` in Colab (T4 GPU) and Run all. Compute: about 3 minutes per route on a T4,
about 10 minutes per route on a laptop CPU.

## Results (test month: June 2025, MAE in seconds, mean of 3 seeds)

| Route | Ahead | Persistence | Linear | LSTM | LSTM-stops | CNN-2D |
|---|---|---|---|---|---|---|
| 111 | 1 | 48.8 | 50.1 | 44.0 | **43.4** | 44.6 |
| 111 | 4 | 131.4 | 136.3 | **127.7** | 128.0 | 130.4 |
| 28 | 1 | 56.0 | 54.7 | 54.3 | 54.5 | **53.2** |
| 28 | 4 | 146.7 | 136.2 | **130.7** | 131.3 | **130.7** |

| Comparison (average MAE over horizons) | Paper | Ours, route 111 | Ours, route 28 |
|---|---|---|---|
| 2D CNN vs. LSTM | −34% (bus), −36% (tram) | **+1.7%** (CNN worse) | **−0.2%** |

- Neural networks beat persistence by 6–8% on average MAE, and by up to 24% at peak hours on route 111 (66.3 → 50.6 s one timepoint ahead).
- **We did not reproduce the 2D advantage.** CNN-2D vs. LSTM differences are 0–3 s; the only significant ones favor the LSTM
  (route 111, 3–4 timepoints ahead) except one small CNN win on route 28 one timepoint ahead.
- The ablation (LSTM-stops ≈ LSTM) shows the 2D *arrangement* of the same information gave no gain.

Full tables: `results/route_*/metrics.csv`, `results/route_*/significance.csv`.

## Follow-up experiments
`code/run_extra.py` runs five follow-ups (also section 4 of the Colab notebook); `code/summarize_extra.py` writes
`results/extra/summary.md` and figures.

| # | Experiment | Question |
|---|---|---|
| E1 | Random train/test split (as in ArrivalNet) | Does the split explain the paper's large 2D gain? |
| E2 | History length 4, 8, 16, 32 trips, CNN resized to ~76k params | Does the CNN catch up with bigger grids? |
| E3 | Size-matched CNN, lr 5e-4, patience 8, all networks | Was the CNN under-sized or under-trained? |
| E4 | Routes 66, 22, 23 | Does the result generalize? |
| E5 | FoldCNN: FFT finds the strongest cycles, folds the sequence into 2D (TimesNet/ArrivalNet style) | Does learned period folding help? |

**Findings** (full tables in `results/extra/summary.md`; CNN vs. LSTM, average MAE change, < 0 = 2D better):

| Condition | Route 111 | Route 28 |
|---|---|---|
| Main result | +1.7% | −0.2% |
| E1 random split | +1.9% | +1.4% |
| E2 history 4 / 8 / 16 / 32 trips | −2.6 / +1.0 / +1.6 / +1.7% | +1.6 / +0.2 / +2.8 / +3.2% |
| E3 size-matched CNN | +2.3% | −0.1% |
| E5 FoldCNN, 4 / 8 / 16 / 32 trips | +1.5 / −1.5 / +5.0 / −1.2% | +0.9 / +1.1 / +2.7 / +4.1% |
| E4 routes 66 / 22 / 23 | +1.8 / +3.3 / −2.1% (5-route mean +0.9%) | |

None comes close to the paper's −34%. A random split makes every model look up to 13% better (route 111) without
helping the CNN; longer history helps the LSTM, not the CNN; and the FFT finds no short repeating cycles to fold on.

```bash
cd code
python -m src.mbta /path/to/MBTA-Bus-Arrival-Departure-Times_2025-0{1..6}.csv --routes 111 28 66 22 23 --direction Inbound --outdir ../data
python run_extra.py --data-dir ../data --out ../results/extra
python summarize_extra.py --results ../results
```

## Conclusion
On MBTA bus data, a 2D representation of recent delays did not beat a 1D LSTM under matched inputs. Follow-ups rule out the
train/test split, CNN size and training, history length, route choice and FFT period folding as explanations. What remains is
the data: MBTA reports only 9–10 timepoints per trip with no short repeating structure, and ArrivalNet used every stop, far more
data and traffic-signal inputs.

## References
- Z. Li, P. Wolf, M. Wang. ArrivalNet: Predicting city-wide bus/tram arrival time with two-dimensional temporal variation
  modeling. arXiv:2410.14742, 2024.
- MBTA Open Data Portal, *MBTA Bus Arrival Departure Times 2025*. Massachusetts Bay Transportation Authority.

## Acknowledgements
Course project for AI for Scientific Discovery (Fall 2026, instructor Nan Jiang), University of Texas at El Paso.
