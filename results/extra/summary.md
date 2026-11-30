# Follow-up experiments

**CNN vs LSTM (%)**: change in MAE (averaged over 1 to 4 timepoints ahead) of the 2D CNN relative to the LSTM. Negative means the CNN is better; ArrivalNet reports about -34% on buses. **Sig. (CNN / LSTM)**: number of horizons (out of 4) where the 95% day-bootstrap CI shows a significant win for the CNN / for the LSTM.

## E1. Does the split explain the gap with the paper?

| Route | Split | LSTM MAE | CNN MAE | CNN vs LSTM (%) | Sig. (CNN / LSTM) | LSTM vs persistence (%) |
|---|---|---|---|---|---|---|
| 111 | date (main) | 83.1 | 84.6 | +1.7 | 0 / 2 | -7.8 |
| 111 | random | 72.5 | 73.9 | +1.9 | 0 / 3 | -13.5 |
| 28 | date (main) | 97.0 | 96.8 | -0.2 | 1 / 0 | -8.1 |
| 28 | random | 93.9 | 95.3 | +1.4 | 0 / 2 | -11.2 |

## E2 + E5. Longer history, and FFT period folding (FoldCNN)

CNN-2D is resized at every history length to about 76k parameters, the LSTM's size.

| Route | Trips (P) | LSTM | CNN-2D | FoldCNN | CNN vs LSTM (%) | Sig. CNN | FoldCNN vs LSTM (%) | Sig. FoldCNN (Fold / LSTM) |
|---|---|---|---|---|---|---|---|---|
| 111 | 4 | 84.1 | 81.9 | 85.3 | -2.6 | 4 / 0 | +1.5 | 0 / 2 |
| 111 | 8 | 83.1 | 84.0 | 81.9 | +1.0 | 0 / 1 | -1.5 | 4 / 0 |
| 111 | 16 | 83.6 | 84.9 | 87.8 | +1.6 | 0 / 1 | +5.0 | 0 / 4 |
| 111 | 32 | 85.2 | 86.6 | 84.2 | +1.7 | 0 / 1 | -1.2 | 1 / 0 |
| 28 | 4 | 95.6 | 97.1 | 96.4 | +1.6 | 0 / 3 | +0.9 | 0 / 2 |
| 28 | 8 | 97.0 | 97.2 | 98.1 | +0.2 | 1 / 0 | +1.1 | 0 / 3 |
| 28 | 16 | 92.7 | 95.3 | 95.3 | +2.8 | 0 / 3 | +2.7 | 0 / 4 |
| 28 | 32 | 89.6 | 92.4 | 93.3 | +3.2 | 0 / 3 | +4.1 | 0 / 4 |

Cycle lengths (in time steps) that FoldCNN's FFT picked on the test set:

- route 111, P=4: [8, 5] (3 seeds)
- route 111, P=8: [16, 10] (3 seeds)
- route 111, P=16: [32, 21] (3 seeds)
- route 111, P=32: [64, 42] (3 seeds)
- route 28, P=4: [8, 5] (3 seeds)
- route 28, P=8: [16, 10] (3 seeds)
- route 28, P=16: [32, 21] (3 seeds)
- route 28, P=32: [32, 42] (3 seeds)

## E3. A size-matched, gently trained CNN

| Route | Setting | CNN params | CNN epochs (per seed) | LSTM | LSTM-stops | CNN-2D | CNN vs LSTM (%) | Sig. (CNN / LSTM) |
|---|---|---|---|---|---|---|---|---|
| 111 | main (CNN 53k, lr 1e-3) | 53,308 | 6/16/18 | 83.1 | 82.7 | 84.6 | +1.7 | 0 / 2 |
| 111 | fair (CNN ~76k, lr 5e-4, patience 8) | 75,238 | 22/24/36 | 83.0 | 83.5 | 84.9 | +2.3 | 0 / 4 |
| 28 | main (CNN 53k, lr 1e-3) | 53,308 | 15/13/14 | 97.0 | 97.3 | 96.8 | -0.2 | 1 / 0 |
| 28 | fair (CNN ~76k, lr 5e-4, patience 8) | 75,238 | 29/16/17 | 97.1 | 98.0 | 97.0 | -0.1 | 1 / 0 |

## E4. Five routes

| Route | Test windows | LSTM | CNN-2D | CNN vs LSTM (%) | Sig. (CNN / LSTM) | LSTM-stops vs LSTM (%) | LSTM vs persistence (%) |
|---|---|---|---|---|---|---|---|
| 111 | 8,220 | 83.1 | 84.6 | +1.7 | 0 / 2 | -0.5 | -7.8 |
| 28 | 6,770 | 97.0 | 96.8 | -0.2 | 1 / 0 | +0.3 | -8.1 |
| 66 | 2,347 | 118.0 | 120.1 | +1.8 | 0 / 2 | +1.0 | -13.3 |
| 22 | 2,158 | 90.2 | 93.1 | +3.3 | 0 / 4 | +0.6 | -9.7 |
| 23 | 4,978 | 84.8 | 82.9 | -2.1 | 3 / 0 | -1.9 | -15.6 |

Mean CNN vs LSTM across 5 routes: **+0.9%** (range -2.1 to +3.3).

