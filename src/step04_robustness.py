"""
STEP 4: robustez do LQG a erros do atuador, e a escolha de R_w.

A Class 14, p. 11 avisa: o LQG não mantém a robustez do LQR (Doyle, 1978).
Testamos isso diretamente: os atuadores reais aplicam (1 + delta) vezes a força comandada,
e o controlador não sabe disso. A malha é estável se todos os polos de malha fechada ficam
dentro do círculo unitário (Class 05, p. 3).

O LQG do Step 3 (R_w só com o ruído da pista) fica instável com poucos por cento de erro
de ganho do atuador, enquanto o LQR tolera erros grandes. O LQR usa a velocidade vertical
absoluta da carroceria, que o filtro de Kalman só obtém integrando o acelerômetro; se o
atuador empurra mais do que o modelo prevê, essa integração deriva e o controle reforça
a deriva.

O erro de força do atuador é uma entrada aleatória do modelo (Class 13, p. 4-5), então
pode ser tratado como ruído. Ele entra por B (R_w recebe B diag(sigma_F^2) B') e, como o
acelerômetro lê a força real, também por D (R_v recebe D diag(sigma_F^2) D').
Na varredura abaixo, um sigma_F maior deixa a malha mais robusta, mas as estimativas
pioram. O projeto final usa p.sigma_force; o Step 5 compara os controladores finais.

  Class 14: p. 11 (o LQG não mantém a robustez do LQR) | Class 05: p. 3 (estabilidade: |polos| < 1)
  Class 12: p. 23 (malha fechada com observador como um único sistema aumentado)
  Class 13: p. 4-5 (ruídos de processo e de medição e suas covariâncias R_w, R_v)

Executar:   python step04_robustness.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'input'))   # parameters.py fica em input/

import analysis as an
import figures as fg
import parameters as p
from design import design_all, design_kalman_full_car
from model import road_profile
from simulation import metrics, simulate

d = design_all()
time = np.arange(0, p.t_final, p.Ts)
road_bump = road_profile(time, 'bump')

# 1. Quais erros de ganho do atuador mantêm a malha estável?
# --------------------------------------------------------------------------
# Class 14, p. 11 (robustez do LQG); Class 05, p. 3 (estável <=> |polos| < 1);
# Class 12, p. 23 (malha fechada como um único sistema aumentado, ver analysis.lqg_loop)
print('=== 1. Closed-loop stability with actuator gain error (tested -90% ... +100%) ===')
for name, label in [('lqr', 'LQR (ideal states)'),
                    ('lqg_plain', 'LQG, R_w = road noise only (Step 3)'),
                    ('lqg', 'LQG, R_w = road noise + actuator uncertainty (final)')]:
    low, high = an.tolerated_gain_error(d, name)
    print(f'  {label:52s} stable from {100 * low:+.0f}% to {100 * high:+.0f}%')

# 2. Escolha de sigma_F (incerteza da força do atuador em R_w)
# --------------------------------------------------------------------------
# Class 13, p. 4-5 (as covariâncias R_w e R_v são escolhas de projeto)
print('\n=== 2. LQG for increasing actuator force uncertainty sigma_F (in R_w and R_v) ===')
print(f'  {"sigma_F":>8s} {"stable gain error":>19s} {"heave RMS":>10s} {"heave-vel est. error":>21s}')
for sigma_F in [0, 30, 100, 300, 1000, 3000]:
    M = design_kalman_full_car(d, sigma_F)                             # sigma_F = 0: filtro do Step 3
    low, high = an.tolerated_gain_error(d, 'lqg', M=M)
    res = simulate(d, time, road_bump, 'lqg', M=M)
    est_err = 100 * np.sqrt(np.mean((res['x'][:, 7] - res['x_hat'][:, 7])**2))
    mark = '   <- final design' if sigma_F == p.sigma_force else ''
    print(f'  {sigma_F:6.0f} N {f"{100 * low:+.0f}% to {100 * high:+.0f}%":>19s} '
          f'{metrics(res)["heave_rms"]:10.3f} {est_err:16.2f} cm/s{mark}')

# 3. Como é a instabilidade (simulação no tempo com +10% de ganho do atuador)
# --------------------------------------------------------------------------
gain = 1.10
long_time = np.arange(0, 10.0, p.Ts)
road_long = road_profile(long_time, 'bump')
res = {name: simulate(d, long_time, road_long, name, actuator_gain=gain)
       for name in ['lqr', 'lqg_plain', 'lqg']}
print(f'\n=== 3. Speed bump with real force = {gain:.2f} x command (10 s) ===')
last = long_time > long_time[-1] - 1.0
for name in res:
    print(f'  {name:10s} max |heave velocity| in the last second = '
          f'{100 * np.max(np.abs(res[name]["x"][last, 7])):.2f} cm/s')

fg.apply_style()
print('Figure saved to', fg.save(fg.gain_error_figure(long_time, res, gain), 'step04_actuator_gain_error'))
