"""
STEP 3: carro completo com 13 sensores ruidosos -> filtro de Kalman -> LQG (R_w só com o ruído da pista).

Mesma ideia do Step 1, agora com 18 estados estimados (carro + pista). A ação integral
usa o ângulo de rolagem estimado, que vem principalmente da IMU: o acelerômetro sente uma
componente da gravidade quando a carroceria rola, e o giroscópio sente a sua taxa.

  FinalProject p. 33 (sensores) | Class 06: p. 11-12, 73-76 e Class 12: p. 8, 10 (observabilidade, detectabilidade)
  Class 13: p. 14, 17 (filtro de Kalman, ganho estacionário) | Class 14: p. 10 (LQG)

Executar:   python step03_full_car_lqg.py
"""

import sys
from pathlib import Path

import control as ct
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'input'))   # parameters.py fica em input/

import figures as fg
import parameters as p
from design import design_all
from model import road_profile
from simulation import print_metrics_table, simulate

d = design_all()

# FinalProject, p. 33 (sensores); Class 06, p. 11-12 (observabilidade) e
# p. 73-76 (detectabilidade); Class 12, p. 8 (sistemas discretos)
print('=== 1. Sensors and observability ===')
print(f'  observability rank with the 13 sensors = {np.linalg.matrix_rank(ct.obsv(d.Ad_a, d.Cy))} of 18')
no_tilt = [i for i in range(13) if i not in (1, 2)]       # remove as componentes da gravidade
print(f'  without the accelerometer gravity components: rank = '
      f'{np.linalg.matrix_rank(ct.obsv(d.Ad_a, d.Cy[no_tilt]))} of 18')
print('  -> still full rank, but then the absolute roll comes only from the road model')
print('     assumption (road returns to zero), and a constant bank looks like a body roll.')

# Class 13, p. 17 (filtro de Kalman estacionário e a dinâmica do seu erro);
# Class 14, p. 10 (compensador LQG)
poles = np.linalg.eigvals(d.Ad_a @ (np.eye(18) - d.M_plain @ d.Cy))
print(f'\n=== 2. Kalman filter (plain) ===\n  largest estimator |pole| = {np.max(np.abs(poles)):.5f}')

time = np.arange(0, p.t_final, p.Ts)
road_bump, road_bank = road_profile(time, 'bump'), road_profile(time, 'bank')
# 'lqg_plain' = filtro de Kalman cujo R_w tem só o ruído da pista (o Step 4 revê R_w)
bump = {'passive': simulate(d, time, road_bump, 'passive'), 'lqr': simulate(d, time, road_bump, 'lqr'),
        'lqg': simulate(d, time, road_bump, 'lqg_plain')}
bank = {'passive': simulate(d, time, road_bank, 'passive'), 'lqr': simulate(d, time, road_bank, 'lqr'),
        'lqg': simulate(d, time, road_bank, 'lqg_plain')}

print('\n=== 3. Speed bump ===')
print_metrics_table(bump, ['passive', 'lqr', 'lqg'])
print('\n=== 4. Banked road ===')
print_metrics_table(bank, ['passive', 'lqr', 'lqg'])
last = time > p.t_final - 1.0
print(f'  LQG force noise std on the bank (last second) = {np.std(bank["lqg"]["F"][last, 0]):.1f} N')

fg.apply_style()
print('Figure saved to', fg.save(fg.estimation_figure(time, bump['lqg'], bank['lqg']),
                                 'step03_full_car_estimation'))
