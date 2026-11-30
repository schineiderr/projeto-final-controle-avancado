"""
STEP 2: carro completo (vertical, rolagem, arfagem + 4 rodas), passiva vs. LQR com estados ideais.

Novidades em relação ao quarto de carro (ver model.py e design.py):
  - 4 atuadores e 4 entradas de pista; as rodas traseiras veem a pista (a + b)/V depois.
  - As alturas da pista são estados do modelo de projeto (o filtro de Kalman do Step 3
    vai estimá-las); elas não são controláveis, mas são estáveis.
  - Objetivo secundário: nivelar a carroceria numa pista inclinada -> ação integral no
    ângulo de rolagem (LQR + I, Class 11). Comparado aqui com um LQR sem ela.


  FinalProject p. 8-9, 15, 22-23 (carroceria, rolagem/arfagem, suspensão) | Class 01: p. 46-54 (polos)
  Class 06: p. 69-72 e Class 12: p. 10, 42-43 (estabilizabilidade; existência da DARE)
  Class 11: p. 17-19 e Class 09: p. 23-31 (ação integral) | Class 04: p. 47 (integral discreta)

Executar:   python step02_full_car_lqr.py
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

# Class 01, p. 46-54 (polos); Class 12, p. 18 (wn = |polo|, xi = -Re(polo)/|polo|)
# Cada modo recebe o nome da coordenada que domina o seu autovetor. Os ângulos são
# multiplicados pela distância até os cantos para serem comparáveis com deslocamentos.
# Um modo com fator de amortecimento > 1 tem dois polos reais e não aparece na lista.
print('=== 1. Natural modes of the passive full car ===')
eigvals, eigvecs = np.linalg.eig(d.A)
coord_names = ['heave', 'roll', 'pitch'] + ['wheel hop'] * 4   # os 4 modos de roda se misturam
to_corner = np.array([1.0, p.E, (p.a + p.b) / 2, 1, 1, 1, 1])
for i in np.argsort(np.abs(eigvals)):
    s = eigvals[i]
    if s.imag > 0:                                  # um polo de cada par conjugado
        motion = coord_names[np.argmax(np.abs(eigvecs[:7, i]) * to_corner)]
        print(f'  fn = {abs(s) / (2 * np.pi):5.2f} Hz   zeta = {-s.real / abs(s):.2f}   {motion}')
print('  (body modes at lower frequencies, wheel-hop modes at higher ones, like the quarter car)')

# Class 06, p. 69-72 (estabilizável: os modos não controláveis são estáveis);
# Class 12, p. 42-43 (a DARE tem solução se (A, B) é estabilizável)
print('\n=== 2. Design model: 14 car + 4 road + 1 roll-integral states ===')
print(f'  controllability rank = {np.linalg.matrix_rank(ct.ctrb(d.Ad_i, d.Bd_i))} of 19')
print('  -> the 4 road states cannot be controlled (the actuators cannot change the road),')
print(f'     but they are stable (pole {np.exp(-p.road_alpha * p.Ts):.5f} < 1): STABILIZABLE, so the LQR exists.')
print(f'  gains: without integral {d.K_noint.shape}, with integral {d.K.shape}')

time = np.arange(0, p.t_final, p.Ts)
road_bump, road_bank = road_profile(time, 'bump'), road_profile(time, 'bank')
bump = {c: simulate(d, time, road_bump, c) for c in ['passive', 'lqr']}
# Class 11, p. 17-19 e Class 09, p. 23-31 (a ação integral remove o erro em regime causado
# por uma perturbação constante: aqui, a inclinação lateral)
bank = {c: simulate(d, time, road_bank, c) for c in ['passive', 'lqr_noint', 'lqr']}

print('\n=== 3. Speed bump ===')
print_metrics_table(bump, ['passive', 'lqr'])
print('\n=== 4. Banked road ===')
print_metrics_table(bank, ['passive', 'lqr_noint', 'lqr'])
print('  -> without integral action a roll angle remains; with it the body ends level.')

fg.apply_style()
print('Figure saved to', fg.save(fg.bank_figure(time, road_bank, bank), 'step02_full_car_bank'))
