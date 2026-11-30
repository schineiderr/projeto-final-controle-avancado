"""
Análise em malha fechada (steps 4 e 5): malhas fechadas como sistemas LTI, teste de
robustez (polos de malha fechada com erro de ganho do atuador) e normas H2 / H-infinito.

Todas as malhas fechadas têm as 4 alturas da pista r como entradas e as 12 variáveis de
desempenho z como saídas. Sem ruído, elas coincidem exatamente com a simulação no tempo.

Class 05, p. 3 (sistema discreto estável <=> todos os polos dentro do círculo unitário).
"""
import control as ct
import numpy as np

import parameters as p


# Malhas fechadas (discretas, entrada r, saída z)
# gain: os atuadores reais aplicam gain x a força comandada (1 = nominal)
# ---------------------------------------------------------------------------
def _e_phi(n):
    e = np.zeros((1, n))
    e[0, 1] = 1.0                       # o ângulo de rolagem é o estado número 1
    return e


def passive_loop(d):
    return ct.ss(d.Ad, d.Erd, d.Cz[:, :14], d.Cz[:, 14:], p.Ts)


def lqr_loop(d, gain=1.0):
    """LQR com integral da rolagem (estado verdadeiro); estado da malha fechada [x; x_I]."""
    Bd, Dz = gain * d.Bd, gain * d.Dz
    Kx, Kr, KI = d.K[:, :14], d.K[:, 14:18], d.K[:, 18:]
    Czx, Czr = d.Cz[:, :14], d.Cz[:, 14:]
    A = np.block([[d.Ad - Bd @ Kx, -Bd @ KI],
                  [p.Ts * _e_phi(14), np.eye(1)]])
    B = np.vstack([d.Erd - Bd @ Kr, np.zeros((1, 4))])
    C = np.hstack([Czx - Dz @ Kx, -Dz @ KI])
    return ct.ss(A, B, C, Czr - Dz @ Kr, p.Ts)


def lqg_loop(d, M, gain=1.0):
    """
    LQG sem ruído; estado da malha fechada [x (14); x_pred (18); x_I (1); u_prev (4)].
    Class 12, p. 23 e Class 08, p. 42-44 (malha fechada com realimentação do estado
    observado escrita como um único sistema aumentado).

    Correção de Kalman:  x_hat = x_pred + M (y - Cy x_pred - Dy u_prev),
    com y = Cyx x + Cyr r + Dy (gain u_prev). Escrita como
        x_hat = Xx x + Xp x_pred + Xu u_prev + Xr r
    e a lei de controle u = -Kh x_hat - KI x_I = Ux x + Up x_pred + UI x_I + Uu u_prev + Ur r.
    """

    Kh, KI = d.K[:, :18], d.K[:, 18:]
    Czx, Czr = d.Cz[:, :14], d.Cz[:, 14:]
    Bd, Dz = gain * d.Bd, gain * d.Dz
    Xx, Xp = M @ d.Cy[:, :14], np.eye(18) - M @ d.Cy
    Xu, Xr = (gain - 1.0) * M @ d.Dy, M @ d.Cy[:, 14:]
    Ux, Up, Uu, Ur, UI = -Kh @ Xx, -Kh @ Xp, -Kh @ Xu, -Kh @ Xr, -KI
    e = _e_phi(18)
    A = np.block([
        [d.Ad + Bd @ Ux,            Bd @ Up,                  Bd @ UI,           Bd @ Uu],
        [d.Ad_a @ Xx + d.Bd_a @ Ux, d.Ad_a @ Xp + d.Bd_a @ Up, d.Bd_a @ UI,      d.Ad_a @ Xu + d.Bd_a @ Uu],
        [p.Ts * e @ Xx,             p.Ts * e @ Xp,            np.eye(1),         p.Ts * e @ Xu],
        [Ux,                        Up,                       UI,                Uu]])
    B = np.vstack([d.Erd + Bd @ Ur, d.Ad_a @ Xr + d.Bd_a @ Ur, p.Ts * e @ Xr, Ur])
    C = np.hstack([Czx + Dz @ Ux, Dz @ Up, Dz @ UI, Dz @ Uu])
    return ct.ss(A, B, C, Czr + Dz @ Ur, p.Ts)


# Teste de robustez: a malha continua estável se os atuadores errarem?
# Class 14, p. 11 (o LQG não mantém a robustez do LQR);
# Class 05, p. 3 (estável <=> todos os polos de malha fechada dentro do círculo unitário)
# ---------------------------------------------------------------------------
def is_stable_with_gain_error(d, controller, delta, M=None):
    """True se a malha continua estável quando os atuadores reais dão (1 + delta) x o comando."""
    if controller == 'lqr':
        sys = lqr_loop(d, 1 + delta)
    else:
        M = M if M is not None else (d.M_plain if controller == 'lqg_plain' else d.M)
        sys = lqg_loop(d, M, 1 + delta)
    return np.max(np.abs(sys.poles())) < 1


def tolerated_gain_error(d, controller, M=None,
                         deltas=(-0.9, -0.75, -0.5, -0.3, -0.2, -0.1, -0.05, -0.02,
                                 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)):
    """Maior faixa contígua dos erros de ganho testados que mantém a estabilidade."""
    low = 0.0
    for dl in sorted([x for x in deltas if x < 0], reverse=True):
        if not is_stable_with_gain_error(d, controller, dl, M):
            break
        low = dl
    high = 0.0
    for dl in sorted([x for x in deltas if x > 0]):
        if not is_stable_with_gain_error(d, controller, dl, M):
            break
        high = dl
    return low, high


# Resposta em frequência e normas (Class 15)
# Class 15, p. 17 (norma H2: (1/2pi) integral de -inf a inf, igual à (1/pi) integral
#     de 0 a inf usada aqui); p. 18 (H-infinito = sup em w do maior valor singular);
#     p. 10 (valores singulares); p. 19 (H-infinito como ganho de pior caso; H2
#     relacionada à resposta ao ruído).
# As duas são lidas da resposta em frequência G(e^{j w Ts}), por uma varredura densa
# em frequência (valores equivalentes de tempo contínuo):
#   H-infinito = PICO em frequência do maior valor singular (pior entrada senoidal)
#   H2         = sqrt( (1/pi) * integral de ||G||_F^2 dw ) (saída RMS para ruído branco unitário)
# ---------------------------------------------------------------------------
def frequency_grid(f_min=1e-3, n=4000):
    return 2 * np.pi * np.logspace(np.log10(f_min), np.log10(0.5 / p.Ts), n)


def frequency_response(sys, w):
    """Resposta complexa, formato (saídas, entradas, len(w))."""
    return sys(np.exp(1j * w * p.Ts), squeeze=False)


def norms(sys, integrate_input=False):
    """
    (H2, H-infinito). integrate_input=True: a entrada é a derivada da entrada do sistema
    (G/(jw)); usado com a velocidade da pista como entrada (altura da pista = sua integral).
    """
    w = frequency_grid()
    H = frequency_response(sys, w)
    if integrate_input:
        H = H / (1j * w)
    h2 = np.sqrt(np.trapezoid(np.sum(np.abs(H)**2, axis=(0, 1)), w) / np.pi)
    hinf = max(np.linalg.svd(H[:, :, i], compute_uv=False)[0] for i in range(len(w)))
    return h2, hinf


def comfort_channel(loop):
    """Linhas das acelerações vertical/rolagem/arfagem, na escala dos cantos: [1, E, (a+b)/2] (todas em m/s^2)."""
    acc = loop[[0, 1, 2], :]
    scale = np.diag([1.0, p.E, (p.a + p.b) / 2])
    return ct.ss(acc.A, acc.B, scale @ acc.C, scale @ acc.D, p.Ts)
