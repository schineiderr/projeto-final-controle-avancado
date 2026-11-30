"""
STEP 1: quarto de carro, passiva vs. LQR vs. LQG.

  Parte A (LQR, estados ideais): polos da suspensão passiva, controlabilidade, discretização
          com segurador de ordem zero, LQR discreto com pesos pela regra de Bryson (ver design_lqr).
  Parte B (LQG): só os sensores ruidosos do FinalProject, p. 33 estão disponíveis e as
          velocidades não são medidas. LQG = o mesmo ganho do LQR aplicado à estimativa do
          filtro de Kalman (princípio da separação):
              sensores y[k] --> filtro de Kalman --> x_hat[k|k] --> u[k] = -K x_hat[k|k] --> planta

Modelo (FinalProject, p. 23), referencial NED (z para baixo), desvios do equilíbrio estático:
    m_s z_s'' = -F_S,   m_u z_u'' = F_S - k_t (z_u - z_r),   F_S = k_s d_S + c_s d_S' + F
    d_S = z_s - z_u é a compressão da suspensão; F > 0 estende a suspensão.
    Estados x = [z_s - z_u, z_s', z_u - z_r, z_u'], perturbação w = z_r' (velocidade da pista):
    com essa escolha todos os estados voltam a zero depois da lombada, como um regulador espera.

  FinalProject p. 23, 33 | Class 01: p. 9-10, 46-54 (espaço de estados, polos) | Class 04: p. 37-45 (ZOH)
  Class 06: p. 11-12, 46-47 e Class 12: p. 8 (observabilidade, controlabilidade)
  Class 10: p. 33 (Bryson) | Class 12: p. 23, 37-43 (princípio da separação, DARE) | Class 05: p. 3
  Class 13: p. 4-5, 14, 17 (ruídos, filtro de Kalman, ganho estacionário) | Class 14: p. 10 (LQG)

Executar:   python step01_quarter_car.py
"""

import sys
from pathlib import Path

import control as ct
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'input'))   # parameters.py fica em input/

import figures as fg
import parameters as p
from design import design_kalman, design_lqr, discretize

# Modelo de um quarto do carro completo
# ---------------------------------------------------------------------------
m_s = p.m / 4                                         # [kg] massa suspensa de um canto (275 kg)
static_tire_deflection = (m_s + p.m_u) * p.g / p.k_t  # [m] limite de perda de contato (~2,75 cm)
t_final = 2.5                                         # [s] tempo de simulação

A = np.array([
    [0.0,             1.0,             0.0,             -1.0],             # x1' = x2 - x4
    [-p.k_s / m_s,    -p.c_s / m_s,    0.0,             p.c_s / m_s],      # x2' = z_s'' = -F_S/m_s
    [0.0,             0.0,             0.0,             1.0],              # x3' = x4 - w
    [p.k_s / p.m_u,   p.c_s / p.m_u,   -p.k_t / p.m_u,  -p.c_s / p.m_u]])  # x4' = z_u''
B = np.array([[0.0], [-1.0 / m_s], [0.0], [1.0 / p.m_u]])
E = np.array([[0.0], [0.0], [-1.0], [0.0]])

# Desempenho z = [aceleração da carroceria, compressão da suspensão, compressão do pneu] = Cz x + Dz F
Cz = np.vstack([A[1, :], [1.0, 0, 0, 0], [0, 0, 1.0, 0]])
Dz = np.vstack([B[1, :], [0.0], [0.0]])

# Sensores y = [deflexão da suspensão, aceleração vertical da IMU, laser] = Cy x + Dy F + v.
# O laser mede a distância da carroceria até a pista: z_r - z_s = -(x1 + x3).
# FinalProject, p. 33 (sensores); Class 13, p. 4-5 (y = C x + D u + v)
Cy = np.vstack([[1.0, 0, 0, 0], A[1, :], [-1.0, 0, -1.0, 0]])
Dy = np.vstack([[0.0], B[1, :], [0.0]])
sigma_v = np.array([p.sigma_susp, p.sigma_accel, p.sigma_laser])

# Parte A: suspensão passiva e LQR
# ---------------------------------------------------------------------------
# Class 01, p. 46-54 (autovalores = polos); Class 12, p. 18 (wn = |polo|, xi = -Re(polo)/|polo|)
print('=== 1. Passive suspension (open loop) ===')
poles = np.linalg.eigvals(A)
for s in poles[poles.imag > 0]:                    # um polo de cada par conjugado
    print(f'  pole {s:.2f}  ->  fn = {abs(s) / (2 * np.pi):.2f} Hz,  zeta = {-s.real / abs(s):.2f}')
print('  (slow mode: body; fast mode: wheel, "wheel hop")')

# A força F consegue mover todos os estados?
# Class 06, p. 46-47 (posto [B AB ... A^(n-1)B] = n); Class 12, p. 8 (vale também para sistemas discretos)
print(f'\n=== 2. Controllability ===\n  rank = {np.linalg.matrix_rank(ct.ctrb(A, B))} (n = 4)')

# Discretização x[k+1] = Ad x[k] + Bd u[k] + Ed w[k]: Class 04, p. 37-45 (segurador de ordem zero).
# LQR com a regra de Bryson direto nos 4 estados (Q diagonal, como no slide):
# Class 12, p. 37-43 (LQR discreto, DARE); Class 10, p. 33 (Bryson); Class 05, p. 3 (|polos| < 1)
Ad, Bd, Ed = discretize(A, B, E)
K = design_lqr(Ad, Bd, np.eye(4), z_max=[p.susp_max, p.vel_max, p.tire_max, p.wheel_vel_max],
               u_max=[p.force_max])
print('\n=== 3. Discrete LQR ===')
print('  gain K =', np.array2string(K, precision=1))
print(f'  largest closed-loop |pole| = {np.max(np.abs(np.linalg.eigvals(Ad - Bd @ K))):.5f} (< 1 => stable)')

# Parte B: filtro de Kalman e LQG
# ---------------------------------------------------------------------------
# Class 06, p. 11-12 (posto [C; CA; ...; CA^(n-1)] = n); Class 12, p. 8 (sistemas discretos)
print('\n=== 4. Observability ===')
print(f'  rank = {np.linalg.matrix_rank(ct.obsv(Ad, Cy))} (n = 4): '
      'all states, including the unmeasured velocities, can be estimated')

# Ruído de processo: a velocidade desconhecida da pista w. Ruído de medição: os sensores.
# Class 13, p. 4-5 (w_k e v_k), p. 14 (ganho de correção P C' S^-1), p. 17 (ganho estacionário;
# dinâmica do erro e[k+1] = (A - L_KF C) e[k] + ..., cujos polos devem estar dentro de |z| < 1)
M = design_kalman(Ad, Ed, Cy, [p.sigma_road_vel], sigma_v)
print('\n=== 5. Kalman filter ===')
print('  correction gain M =\n', np.array2string(M, precision=3, prefix='  '))
est_poles = np.linalg.eigvals(Ad @ (np.eye(4) - M @ Cy))
print('  estimator poles |z| =', np.array2string(np.abs(est_poles), precision=5))
print('  time constants      =', np.array2string(-p.Ts / np.log(np.abs(est_poles)), precision=3), 's')
# O polo mais lento é o carro inteiro subindo ou descendo a velocidade constante junto com a
# pista (como ao subir uma rampa): nenhum sensor distingue isso do carro parado.

# ---------------------------------------------------------------------------
# Simulação na lombada
# ---------------------------------------------------------------------------
time = np.arange(0, t_final, p.Ts)
s = p.V * (time - p.bump_start)
on_bump = (s >= 0) & (s <= p.bump_length)
phase = 2 * np.pi * s / p.bump_length
z_r = -np.where(on_bump, p.bump_height / 2 * (1 - np.cos(phase)), 0.0)    # NED: solo subindo -> z_r < 0
w = -np.where(on_bump, p.bump_height / 2 * (2 * np.pi * p.V / p.bump_length) * np.sin(phase), 0.0)
noise = np.random.default_rng(p.noise_seed).normal(size=(len(time), 3)) * sigma_v


def simulate(mode):
    """
    'passive': u = 0     'lqr': u = -K x (estado verdadeiro)     'lqg': u = -K x_hat (Kalman)
    Class 13, p. 14 (inovação -> correção -> predição); Class 14, p. 10 (LQG).
    A IMU amostra enquanto o atuador ainda mantém u[k-1] (segurador de ordem zero), então a
    aceleração medida usa u[k-1]; isso também evita um laço algébrico.
    """

    x, x_pred, u_prev = np.zeros((4, 1)), np.zeros((4, 1)), np.zeros((1, 1))
    z, F = np.zeros((len(time), 3)), np.zeros(len(time))
    x_log, x_hat_log = np.zeros((len(time), 4)), np.zeros((len(time), 4))
    for k in range(len(time)):
        y = Cy @ x + Dy @ u_prev + noise[k].reshape(3, 1)              # sensores
        x_hat = x_pred + M @ (y - Cy @ x_pred - Dy @ u_prev)           # correção de Kalman
        u = {'passive': np.zeros((1, 1)), 'lqr': -K @ x, 'lqg': -K @ x_hat}[mode]
        z[k], F[k] = (Cz @ x + Dz @ u).ravel(), u[0, 0]
        x_log[k], x_hat_log[k] = x.ravel(), x_hat.ravel()
        x = Ad @ x + Bd @ u + Ed * w[k]                                # planta verdadeira
        x_pred = Ad @ x_hat + Bd @ u                                   # predição de Kalman
        u_prev = u
    return z, F, x_log, x_hat_log


sims = {mode: simulate(mode) for mode in ['passive', 'lqr', 'lqg']}
print('\n=== 6. Speed bump ===')
print(f'  {"":8s} {"accel RMS":>10s} {"accel peak":>10s} {"susp max":>9s} {"tire ext":>9s} {"F max":>7s}')
print(f'  {"":8s} {"[m/s2]":>10s} {"[m/s2]":>10s} {"[cm]":>9s} {"[cm]":>9s} {"[N]":>7s}')
for name, (z, F, _, _) in sims.items():
    print(f'  {name:8s} {np.sqrt(np.mean(z[:, 0]**2)):10.3f} {np.max(np.abs(z[:, 0])):10.2f} '
          f'{100 * np.max(np.abs(z[:, 1])):9.2f} {100 * np.max(-z[:, 2]):9.2f} {np.max(np.abs(F)):7.0f}')
print(f'  tire extension limit (loss of contact) = {100 * static_tire_deflection:.2f} cm')
_, F_lqg, x_true, x_hat = sims['lqg']
print('  LQG estimation error RMS =',
      np.array2string(np.sqrt(np.mean((x_true - x_hat)**2, axis=0)), precision=4), '[m, m/s, m, m/s]')
print(f'  LQG force std on flat road (sensor noise reaching the actuator) = '
      f'{np.std(F_lqg[time > t_final - 0.5]):.1f} N')


# Figuras
# ---------------------------------------------------------------------------
fg.apply_style()
plt = fg.plt

# Pista, aceleração da carroceria, compressões da suspensão e do pneu, força do atuador
fig, axes = plt.subplots(5, 1, figsize=(fg.TEXT_WIDTH, 7.0), sharex=True)
axes[0].plot(time, 100 * z_r, color=fg.GRAY)
for name, (z, F, _, _) in sims.items():
    style = fg.style(name)
    axes[1].plot(time, z[:, 0], **style)
    axes[2].plot(time, 100 * z[:, 1], **style)
    axes[3].plot(time, 100 * z[:, 2], **style)
    axes[4].plot(time, F, **style)
axes[3].axhline(-100 * static_tire_deflection, color=fg.GRAY, linestyle=':', linewidth=1)
axes[3].text(time[-1], -100 * static_tire_deflection, 'perda de contato',
             ha='right', va='top', fontsize=7, color=fg.DARK)
for ax, label in zip(axes, ['Pista $z_r$ [cm]', 'Acel. carroceria\n[m/s²]', 'Compr. suspensão\n[cm]',
                            'Compr. pneu\n[cm]', 'Força do\natuador [N]']):
    ax.set_ylabel(label)
axes[0].set_title('Referencial NED: z positivo para baixo', fontsize=8, loc='left')
axes[4].set_xlabel('Tempo [s]')
axes[1].legend(loc='upper right', ncol=3)
fig.align_ylabels(axes)
print('Figure saved to', fg.save(fig, 'step01_bump'))

# Estados verdadeiros vs. estimativa de Kalman (LQG)
fig, axes = plt.subplots(4, 1, figsize=(fg.TEXT_WIDTH, 5.6), sharex=True)
names = ['Defl. suspensão\n[cm]', 'Vel. carroceria\n[cm/s]', 'Defl. pneu\n[cm]', 'Vel. roda\n[cm/s]']
for i, ax in enumerate(axes):
    ax.plot(time, 100 * x_true[:, i], color=fg.DARK, label='Verdadeiro')
    ax.plot(time, 100 * x_hat[:, i], color=fg.STYLE['lqg']['color'], linestyle='--', label='Estimativa de Kalman')
    ax.set_ylabel(names[i])
for i in (1, 3):
    axes[i].text(0.01, 0.92, 'não medida', transform=axes[i].transAxes, fontsize=7, va='top', color=fg.DARK)
axes[0].legend(loc='upper right', ncol=2)
axes[-1].set_xlabel('Tempo [s]')
axes[-1].set_xlim(0, 1.2)
fig.align_ylabels(axes)
print('Figure saved to', fg.save(fig, 'step01_kalman_estimation'))
