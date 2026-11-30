"""
Projeto dos controladores: discretização, LQR (regra de Bryson + ação integral) e filtro de Kalman.
design_all() monta todas as matrizes e ganhos usados no projeto.
"""

from types import SimpleNamespace

import control as ct
import numpy as np
import scipy.linalg as sla

import parameters as p
from model import car_matrices, design_model, lqr_outputs, measurement_outputs, performance_outputs


def discretize(A, B, E):
    """
    Segurador de ordem zero:  x[k+1] = Ad x[k] + Bd u[k] + Ed w[k],  com Ad = e^(A Ts) e
    Bd = (integral de e^(A s) ds de 0 a Ts) B.
    Class 04, p. 37-45 (discretização com ZOH).
    """

    n_u = B.shape[1]
    sys_d = ct.c2d(ct.ss(A, np.hstack([B, E]), np.eye(A.shape[0]), 0), p.Ts, method='zoh')
    return sys_d.A, sys_d.B[:, :n_u], sys_d.B[:, n_u:]


def add_integral_action(Ad, Bd, Cz, C_int):
    """
    Ação integral (LQR + I): novo estado x_I[k+1] = x_I[k] + Ts C_int x[k], acrescentado ao
    estado e às variáveis do LQR (assim ele recebe o seu próprio peso de Bryson).
    Class 11, p. 17-19 (LQR com termo integral: estado aumentado [x; I_e], peso Q_i);
    Class 09, p. 23-31 (ação integral -> erro nulo em regime);
    Class 04, p. 47 (integral discreta por Euler direto: y[k+1] = y[k] + Ts x[k]).
    """

    n, n_i = Ad.shape[0], C_int.shape[0]
    Ad_i = np.block([[Ad, np.zeros((n, n_i))],
                     [p.Ts * C_int, np.eye(n_i)]])
    Bd_i = np.vstack([Bd, np.zeros((n_i, Bd.shape[1]))])
    Cz_i = np.block([[Cz, np.zeros((Cz.shape[0], n_i))],
                     [np.zeros((n_i, n)), np.eye(n_i)]])
    return Ad_i, Bd_i, Cz_i


def design_lqr(Ad, Bd, Cz, z_max, u_max):
    """
    LQR discreto que minimiza  J = sum( z' W z + u' R u )  com  z = Cz x,
    regra de Bryson  W = diag(1/z_max^2),  R = diag(1/u_max^2).
    Como z' W z = x' (Cz' W Cz) x, este é o LQR usual com Q = Cz' W Cz (simétrica,
    Q >= 0). Quando as variáveis ponderadas são os próprios estados, Cz = I e Q é a
    matriz diagonal dos slides. Retorna o ganho K (u = -K x).
    Class 12, p. 37-43 (LQR discreto de horizonte infinito e sua equação de Riccati,
    DARE; existe solução se (A, B) é estabilizável e (A, Q) é detectável);
    Class 10, p. 33 (regra de Bryson).
    """

    W = np.diag(1.0 / np.asarray(z_max, dtype=float)**2)
    R = np.diag(1.0 / np.asarray(u_max, dtype=float)**2)
    Q = Cz.T @ W @ Cz
    Q = (Q + Q.T) / 2                                   # remove a assimetria de arredondamento
    K, _, _ = ct.dlqr(Ad, Bd, Q, R)
    return K


def design_kalman(Ad, Ew, Cy, sigma_w, sigma_v, Rv_extra=0.0):
    """
    Filtro de Kalman discreto estacionário. Ruído de processo Ew w (desvio-padrão sigma_w),
    ruído de medição v (desvio-padrão sigma_v), então  Rw = Ew diag(sigma_w^2) Ew'  e
    Rv = diag(sigma_v^2) + Rv_extra.
    P resolve a DARE (dual da do LQR); ganho de correção
        M = P Cy' (Cy P Cy' + Rv)^-1
    usado como  x_hat[k|k] = x_hat[k|k-1] + M (y[k] - y_hat[k]),  x_hat[k+1|k] = Ad x_hat[k|k] + Bd u[k].
    Class 13, p. 14 (algoritmo recursivo: inovação, ganho de correção
    K_k = P C' S^-1, predição); p. 16 (dualidade com o LQR); p. 17 (filtro
    estacionário: DARE para P e ganho constante). O nosso M é o ganho de correção
    da p. 14 com o P estacionário; o ganho L_KF da p. 17 é Ad M (o mesmo filtro
    escrito na forma de predição). Retorna o ganho M.
    """

    Rw = Ew @ np.diag(np.asarray(sigma_w, dtype=float)**2) @ Ew.T
    Rv = np.diag(np.asarray(sigma_v, dtype=float)**2) + Rv_extra
    P = sla.solve_discrete_are(Ad.T, Cy.T, Rw, Rv)
    return P @ Cy.T @ np.linalg.inv(Cy @ P @ Cy.T + Rv)


def design_kalman_full_car(d, sigma_force):
    """
    Filtro de Kalman do carro completo com a incerteza da força do atuador sigma_force nas
    duas covariâncias (ver parameters.sigma_force):
        R_w = E diag(sigma_road^2) E' + B diag(sigma_force^2) B'
        R_v = diag(sigma_v^2)         + D diag(sigma_force^2) D'
    sigma_force = 0 dá o filtro simples do Step 3 (só o ruído da pista).
    Class 13, p. 4-5 (R_w e R_v são as covariâncias de w_k e v_k).
    """

    if sigma_force == 0:
        return design_kalman(d.Ad_a, d.Ed_a, d.Cy, [p.sigma_road_vel] * 4, d.sigma_v)
    force_var = np.diag([sigma_force**2] * 4)
    return design_kalman(d.Ad_a, np.hstack([d.Ed_a, d.Bd_a]), d.Cy,
                         [p.sigma_road_vel] * 4 + [sigma_force] * 4, d.sigma_v,
                         Rv_extra=d.Dy @ force_var @ d.Dy.T)


def design_all():
    """Todas as matrizes e ganhos do projeto, em um único namespace `d`."""

    d = SimpleNamespace()
    # Carro verdadeiro (14 estados) e modelo de projeto (18 estados: carro + alturas da pista)
    d.A, d.B, d.E_r = car_matrices()
    d.Ad, d.Bd, d.Erd = discretize(d.A, d.B, d.E_r)
    d.A_a, d.B_a, d.E_a = design_model(d.A, d.B, d.E_r)
    d.Ad_a, d.Bd_a, d.Ed_a = discretize(d.A_a, d.B_a, d.E_a)
    d.Cz, d.Dz = performance_outputs(d.A_a, d.B_a)
    d.Cy, d.Dy = measurement_outputs(d.A_a, d.B_a)

    # LQR (Bryson). Velocidades de rolagem/arfagem: limites que dão vel_max nos cantos.
    C_lqr = lqr_outputs()
    z_max = ([p.vel_max, p.vel_max / p.E, p.vel_max / ((p.a + p.b) / 2), p.roll_max]
             + [p.susp_max] * 4 + [p.tire_max] * 4)
    u_max = [p.force_max] * 4
    d.K_noint = design_lqr(d.Ad_a, d.Bd_a, C_lqr, z_max, u_max)              # 4 x 18
    C_roll = np.zeros((1, 18))
    C_roll[0, 1] = 1.0
    d.Ad_i, d.Bd_i, C_lqr_i = add_integral_action(d.Ad_a, d.Bd_a, C_lqr, C_roll)
    d.K = design_lqr(d.Ad_i, d.Bd_i, C_lqr_i, z_max + [p.roll_int_max], u_max)  # 4 x 19

    # Filtros de Kalman: "simples" (só o ruído da pista, Step 3) e final (ruído da pista +
    # incerteza da força do atuador em R_w e R_v; ver parameters.sigma_force e Step 4).
    d.sigma_v = np.array([p.sigma_accel] * 3 + [p.sigma_gyro] * 2
                         + [p.sigma_susp] * 4 + [p.sigma_laser] * 4)
    d.M_plain = design_kalman_full_car(d, 0)
    d.M = design_kalman_full_car(d, p.sigma_force)
    return d
