"""
STEP 5: comparação final dos controladores no carro completo (item obrigatório 4).

Projetos finais: passiva (referência), LQR com estados ideais, e LQG = filtro de Kalman
(R_w com ruído da pista + incerteza da força do atuador, Step 4) + o mesmo ganho do LQR.
Os dois controladores ativos têm ação integral na rolagem.

  1. Domínio do tempo: lombada e pista inclinada.
  2. Qualidade da estimação: filtro de Kalman com o R_w do Step 3 vs. R_w final (Step 4).
  3. Domínio da frequência: malhas fechadas como sistemas LTI (conferidas com a simulação),
     módulos de Bode e normas H2 / H-infinito do canal de conforto (Class 15).

  FinalProject p. 3 (obrigatório: comparação dos controladores)
  Class 12: p. 23 (malha fechada com observador como um único sistema LTI)
  Class 15: p. 17 (norma H2), p. 18 (norma H-infinito), p. 19 (significado: pior caso / resposta ao ruído)

Executar:   python step05_comparison.py
"""

import sys
from pathlib import Path

import control as ct
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'input'))   # parameters.py fica em input/

import analysis as an
import figures as fg
import parameters as p
from design import design_all
from model import road_profile
from simulation import metrics, print_metrics_table, simulate

d = design_all()
time = np.arange(0, p.t_final, p.Ts)
road_bump, road_bank = road_profile(time, 'bump'), road_profile(time, 'bank')

# 1. Domínio do tempo
# --------------------------------------------------------------------------
# FinalProject, p. 3 (item obrigatório: comparar os controladores)
bump = {c: simulate(d, time, road_bump, c) for c in ['passive', 'lqr', 'lqg', 'lqg_plain']}
bank = {c: simulate(d, time, road_bank, c) for c in ['passive', 'lqr_noint', 'lqr', 'lqg']}

print('=== 1a. Speed bump ===')
print_metrics_table(bump, ['passive', 'lqr', 'lqg'])
print(f'\n=== 1b. Banked road (bank angle {np.rad2deg(np.arctan(p.bank_height / (2 * p.E))):.2f} deg) ===')
print_metrics_table(bank, ['passive', 'lqr_noint', 'lqr', 'lqg'])
last = time > p.t_final - 1.0
print(f'  LQG force noise std on the bank (last second): {np.std(bank["lqg"]["F"][last, 0]):.1f} N')

# 2. Qualidade da estimação. O R_w final troca precisão de estimação por robustez: ao
#    "desconfiar" da força do atuador, o filtro atribui parte do movimento a erros de força.
# --------------------------------------------------------------------------
print('\n=== 2. Kalman estimation error RMS on the speed bump ===')
for name, label in [('lqg_plain', 'R_w step 3'), ('lqg', 'final R_w')]:
    err = bump[name]['x'] - bump[name]['x_hat']
    rms_err = lambda i: np.sqrt(np.mean(err[:, i]**2))
    print(f'  {label:12s} heave vel {100 * rms_err(7):.2f} cm/s, pitch {np.rad2deg(rms_err(2)):.3f} deg, '
          f'road height FL {100 * rms_err(14):.2f} cm   (heave accel RMS {metrics(bump[name])["heave_rms"]:.3f})')

# 3. Domínio da frequência
# --------------------------------------------------------------------------
# Class 12, p. 23 (observador + realimentação de estados escritos como um único sistema aumentado)
loops = {'passive': an.passive_loop(d), 'lqr': an.lqr_loop(d), 'lqg': an.lqg_loop(d, d.M)}

# Conferência: o modelo LTI e a simulação no tempo são o mesmo sistema (sem ruído)
z_sim = simulate(d, time, road_bump, 'lqg', noise_factor=0.0)['z']
z_lti = ct.forced_response(loops['lqg'], T=time, U=road_bump.T).outputs.T
print(f'\n=== 3. Frequency domain ===\n  check: max |simulation - LTI model| = {np.max(np.abs(z_sim - z_lti)):.1e}')

# Normas. Entrada: as 4 velocidades da pista como ruído branco (a mesma hipótese de pista do
# filtro de Kalman). Saída: acelerações da carroceria na escala dos cantos (todas em m/s^2).
# H2 = aceleração RMS numa pista aleatória assim; H-infinito = pior pista senoidal.
# Class 15, p. 17 (H2), p. 18 (H-infinito), p. 19 (H-infinito = ganho de pior caso;
# H2 = resposta ao ruído branco)
print('  Norms of the comfort channel: road velocities (white noise) -> body accelerations')
print(f'  {"":10s} {"H2":>8s} {"vs passive":>11s} {"H-inf":>8s} {"vs passive":>11s}')
nrm = {name: an.norms(an.comfort_channel(loop), integrate_input=True) for name, loop in loops.items()}
for name, (h2, hinf) in nrm.items():
    h2_0, hinf_0 = nrm['passive']
    print(f'  {name:10s} {h2:8.3f} {100 * (h2 / h2_0 - 1):+10.0f}% {hinf:8.3f} {100 * (hinf / hinf_0 - 1):+10.0f}%')

# Módulos de Bode para dois padrões de pista
# Class 15, p. 18 (a norma H-infinito é o pico dessas curvas)
f = np.logspace(np.log10(0.05), np.log10(50), 600)
w = 2 * np.pi * f
in_phase, left_only = np.ones(4), np.array([1.0, 0.0, 1.0, 0.0])
responses = {}
for name in ['passive', 'lqr', 'lqg']:
    H = an.frequency_response(loops[name], w)
    responses[name] = (np.abs(H[0].T @ in_phase),                          # acel. vertical / pista
                       np.abs(H[10].T @ in_phase),                         # pneu traseiro esquerdo / pista
                       np.abs(H[3].T @ left_only) * np.rad2deg(1) / 100)   # rolagem [graus] / [cm]

# Figuras
# --------------------------------------------------------------------------
fg.apply_style()
for fig, name in [(fg.bump_figure(time, road_bump, bump), 'step05_bump'),
                  (fg.estimation_figure(time, bump['lqg'], bank['lqg']), 'step05_estimation'),
                  (fg.frequency_response_figure(f, responses), 'step05_frequency_response')]:
    print('Figure saved to', fg.save(fig, name))
