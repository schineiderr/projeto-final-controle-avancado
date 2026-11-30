"""
Simulação no tempo do carro completo em malha fechada (papel do Simulink).

A cada amostra k:  1. os sensores medem o carro verdadeiro (+ ruído)   2. correção de Kalman (LQG)
                   3. lei de controle                                  4. passo do carro e predição de Kalman
O carro verdadeiro é o modelo de 14 estados excitado pela pista real; o controlador e o
filtro de Kalman usam o modelo de projeto de 18 estados (carro + estados da pista).
Class 13, p. 14 (passos do filtro de Kalman: inovação, correção, predição);
Class 14, p. 10 (LQG: u = -K_LQR x_hat, princípio da separação);
Class 04, p. 37 (segurador de ordem zero: o comando é mantido durante cada amostra).
"""

import numpy as np

import parameters as p


def simulate(d, time, z_r, controller, noise_factor=1.0, M=None, actuator_gain=1.0):
    """
    controller: 'passive'   F = 0
                'lqr_noint' F = -K_noint [x; z_r]         (estado verdadeiro, sem ação integral)
                'lqr'       F = -K [x; z_r; x_I]          (estado verdadeiro, integral da rolagem)
                'lqg_plain' F = -K [x_hat; x_I]           (filtro de Kalman, R_w: só o ruído da pista)
                'lqg'       F = -K [x_hat; x_I]           (filtro de Kalman, R_w: pista + força do atuador: projeto final)
    noise_factor: multiplica o ruído dos sensores (só LQG); M: ganho de Kalman opcional.
    actuator_gain: os atuadores reais aplicam actuator_gain x a força comandada (teste de
    robustez do Step 4); o controlador e o filtro de Kalman não sabem disso.
    Retorna um dict: 'z' (n, 12) desempenho, 'F' (n, 4) forças comandadas, 'x' e 'x_hat' (n, 18).
    """

    lqg = controller.startswith('lqg')
    integral = controller in ('lqr', 'lqg', 'lqg_plain')
    K = d.K_noint if controller == 'lqr_noint' else d.K
    if M is None:
        M = d.M_plain if controller == 'lqg_plain' else d.M
    rng = np.random.default_rng(p.noise_seed)
    noise = rng.normal(size=(len(time), 13)) * d.sigma_v * noise_factor

    n = len(time)
    x = np.zeros((14, 1))            # estado do carro verdadeiro
    x_int = np.zeros((1, 1))         # integral do ângulo de rolagem
    x_pred = np.zeros((18, 1))       # predição de Kalman x_hat[k|k-1]
    u_prev = np.zeros((4, 1))        # F[k-1] comandada: ainda mantida quando os sensores amostram (ZOH)
    log = {'z': np.zeros((n, 12)), 'F': np.zeros((n, 4)),
           'x': np.zeros((n, 18)), 'x_hat': np.zeros((n, 18))}

    for k in range(n):
        road = z_r[k].reshape(4, 1)
        x_true = np.vstack([x, road])

        # 1-2. Sensores e correção de Kalman
        if lqg:
            y = d.Cy @ x_true + d.Dy @ (actuator_gain * u_prev) + noise[k].reshape(13, 1)
            x_hat = x_pred + M @ (y - d.Cy @ x_pred - d.Dy @ u_prev)
        else:
            x_hat = x_true                                 # medição ideal
        # 3. Lei de controle
        if controller == 'passive':
            u = np.zeros((4, 1))
        elif integral:
            u = -K @ np.vstack([x_hat, x_int])
        else:
            u = -K @ x_hat
        # Registro
        log['z'][k] = (d.Cz @ x_true + d.Dz @ (actuator_gain * u)).ravel()
        log['F'][k] = u.ravel()
        log['x'][k] = x_true.ravel()
        log['x_hat'][k] = x_hat.ravel()
        # 4. Um passo à frente
        x_int = x_int + p.Ts * x_hat[1:2]
        x = d.Ad @ x + d.Bd @ (actuator_gain * u) + d.Erd @ road      # força real no carro
        if lqg:
            x_pred = d.Ad_a @ x_hat + d.Bd_a @ u
        u_prev = u
    return log


def print_metrics_table(results, names):
    """Imprime uma linha de métricas por controlador."""

    print(f'  {"":10s} {"heave RMS":>9s} {"heave pk":>8s} {"roll acc":>8s} {"pitch RMS":>9s} {"pitch pk":>8s} '
          f'{"susp max":>8s} {"tire F":>7s} {"tire R":>7s} {"F max":>6s} {"roll end":>8s}')
    print(f'  {"":10s} {"[m/s2]":>9s} {"[m/s2]":>8s} {"RMS r/s2":>8s} {"[r/s2]":>9s} {"[r/s2]":>8s} '
          f'{"[cm]":>8s} {"ext cm":>7s} {"ext cm":>7s} {"[N]":>6s} {"[deg]":>8s}')
    for name in names:
        m = metrics(results[name])
        print(f'  {name:10s} {m["heave_rms"]:9.3f} {m["heave_peak"]:8.2f} {m["roll_acc_rms"]:8.3f} '
              f'{m["pitch_rms"]:9.3f} {m["pitch_peak"]:8.2f} {m["susp_max_cm"]:8.2f} '
              f'{m["tire_front_max_cm"]:7.2f} {m["tire_rear_max_cm"]:7.2f} {m["force_max"]:6.0f} '
              f'{m["roll_end_deg"]:+8.2f}')
    print(f'  tire extension limits (loss of contact): front {100 * p.static_tire_deflection_front:.2f} cm, '
          f'rear {100 * p.static_tire_deflection_rear:.2f} cm')


def metrics(res):
    """Métricas de conforto, nivelamento e segurança de uma simulação."""

    z, F = res['z'], res['F']
    rms = lambda v: float(np.sqrt(np.mean(v**2)))
    return {'heave_rms': rms(z[:, 0]), 'roll_acc_rms': rms(z[:, 1]), 'pitch_rms': rms(z[:, 2]),
            'heave_peak': float(np.max(np.abs(z[:, 0]))), 'pitch_peak': float(np.max(np.abs(z[:, 2]))),
            'susp_max_cm': 100 * float(np.max(np.abs(z[:, 4:8]))),
            # maior extensão do pneu (compressão negativa): comparada com o limite estático
            'tire_front_max_cm': 100 * float(np.max(-z[:, 8:10])),
            'tire_rear_max_cm': 100 * float(np.max(-z[:, 10:12])),
            'force_max': float(np.max(np.abs(F))),
            'roll_end_deg': float(np.rad2deg(np.mean(z[-int(1 / p.Ts):, 3])))}  # média do último segundo
