"""
Modelo linear do carro completo com suspensão ativa (7 graus de liberdade), referencial NED.

Hipóteses: corpo rígido plano, pequenos ângulos, mola-amortecedor-atuador independente em
cada canto, vertical à carroceria, massas não suspensas, pneus elásticos com contato pontual.
Só a dinâmica vertical é modelada (veículo em linha reta, velocidade constante).
FinalProject, p. 15 (corpo rígido plano), p. 22-23 (suspensão: mola, amortecedor, atuador
de força, massa não suspensa, mola do pneu), p. 8-9 (geometria de rolagem/arfagem).

Referencial (NED, slides): x para a frente, y para a direita, z para baixo, origem
no CG; deslocamentos medidos a partir do equilíbrio estático (assim a gravidade se cancela).

Coordenadas generalizadas:  q = [z, phi, theta, z_u1, z_u2, z_u3, z_u4]
    z      deslocamento vertical da carroceria (positivo para baixo)
    phi    rolagem (rotação em torno de x; phi > 0 abaixa o lado direito)
    theta  arfagem (rotação em torno de y; theta > 0 levanta a frente)
    z_ui   roda i (positivo para baixo)
Cantos: 1 dianteiro esquerdo, 2 dianteiro direito, 3 traseiro esquerdo, 4 traseiro direito.

Posição vertical (para baixo) da carroceria sobre o canto i, para pequenos ângulos:
    z_si = z + y_i phi - x_i theta,   ou seja,  z_s = T q_body,   linhas de T = [1, y_i, -x_i]

Suspensão e pneu, como no FinalProject, p. 23 (escritos como desvios do equilíbrio):
    compressão da suspensão  d_si = z_si - z_ui                       (projeto: d_S = d - z_w)
    força da suspensão       F_Si = k_s d_si + c_s d_si' + F_i        (projeto: F_S = k_S d_S + c_S d_S' + F_SA)
    compressão do pneu       d_Ti = z_ui - z_ri                       (projeto: d_T = e - (h_z - z_w))
    roda i:      m_u z_ui'' = F_Si - k_t d_Ti                         (projeto: m_w z_w'' = F_S + m_w g - k_T d_T)
    carroceria:  diag(m, J_xx, J_yy) q_body'' = -T' F_S               (F_S empurra a carroceria para cima, -z)
F_i > 0 estende a suspensão: empurra a carroceria para cima e a roda para baixo.

Forma matricial:  M q'' + C q' + K q = H_F F + H_r z_r,   estado x = [q; q'] (14).
Class 01, p. 9-10 (EDOs escritas como sistema em espaço de estados x' = A x + B u).

O fim deste arquivo tem os perfis de pista usados como cenários de teste (lombada e
pista com inclinação lateral).
"""

import numpy as np

import parameters as p


def corner_matrix():
    """T (4x3): carroceria [vertical, rolagem, arfagem] -> posição vertical dos 4 cantos (para baixo)."""
    #                  z    phi (y_i)   theta (-x_i)
    return np.array([[1.0, -p.E,       -p.a],    # 1 dianteiro esquerdo (y = -E: esquerda é y negativo)
                     [1.0, +p.E,       -p.a],    # 2 dianteiro direito
                     [1.0, -p.E,       +p.b],    # 3 traseiro esquerdo  (x = -b)
                     [1.0, +p.E,       +p.b]])   # 4 traseiro direito


def car_matrices():
    """Modelo contínuo x' = A x + B F + E_r z_r (14 estados, 4 forças, 4 alturas da pista)."""
    T = corner_matrix()
    I4, Z34 = np.eye(4), np.zeros((3, 4))
    M = np.block([[np.diag([p.m, p.J_xx, p.J_yy]), Z34],
                  [Z34.T, p.m_u * I4]])
    K = np.block([[p.k_s * T.T @ T, -p.k_s * T.T],
                  [-p.k_s * T, (p.k_s + p.k_t) * I4]])
    C = np.block([[p.c_s * T.T @ T, -p.c_s * T.T],
                  [-p.c_s * T, p.c_s * I4]])
    H_F = np.vstack([-T.T, I4])          # atuador: carroceria empurrada para cima (-z), roda para baixo (+z)
    H_r = np.vstack([Z34, p.k_t * I4])   # a pista empurra a roda através do pneu
    M_inv = np.linalg.inv(M)
    A = np.block([[np.zeros((7, 7)), np.eye(7)],
                  [-M_inv @ K, -M_inv @ C]])
    B = np.vstack([np.zeros((7, 4)), M_inv @ H_F])
    E_r = np.vstack([np.zeros((7, 4)), M_inv @ H_r])
    return A, B, E_r


def design_model(A, B, E_r):
    """
    Acrescenta as 4 alturas da pista como estados (z_r' = -alpha z_r + w).
    Estado de projeto x_a = [x (14); z_r (4)] (18):   x_a' = A_a x_a + B_a F + E_a w.
    Mesma ideia do estado aumentado da Class 14, p. 7 e 13 (estimar grandezas extras
    acrescentando-as ao estado). Os estados da pista não são controláveis, mas são
    estáveis, então o sistema continua estabilizável (Class 06, p. 69-72).
    """

    A_a = np.block([[A, E_r],
                    [np.zeros((4, 14)), -p.road_alpha * np.eye(4)]])
    B_a = np.vstack([B, np.zeros((4, 4))])
    E_a = np.vstack([np.zeros((14, 4)), np.eye(4)])
    return A_a, B_a, E_a


def _susp_tire_rows():
    T, I4 = corner_matrix(), np.eye(4)
    C_susp = np.hstack([T, -I4, np.zeros((4, 7)), np.zeros((4, 4))])        # z_si - z_ui
    C_tire = np.hstack([np.zeros((4, 3)), I4, np.zeros((4, 7)), -I4])       # z_ui - z_ri
    return C_susp, C_tire


def lqr_outputs():
    """
    Variáveis ponderadas pelo LQR (todas são combinações dos 18 estados de projeto):
        velocidades vertical, de rolagem e de arfagem (conforto), ângulo de rolagem
        (nivelamento), 4 compressões da suspensão (batentes), 4 compressões do pneu (aderência).
    Com os pesos de Bryson W, o custo é sum(z' W z + u' R u) = sum(x' Q x + u' R u), com
    Q = Cz' W Cz: uma matriz simétrica Q >= 0, como o LQR exige.
    Class 10, p. 33 (regra de Bryson); Class 12, p. 42-43 (Q >= 0, R > 0).
    """

    C_vel = np.zeros((3, 18))
    C_vel[0, 7], C_vel[1, 8], C_vel[2, 9] = 1.0, 1.0, 1.0
    C_roll = np.zeros((1, 18))
    C_roll[0, 1] = 1.0
    C_susp, C_tire = _susp_tire_rows()
    return np.vstack([C_vel, C_roll, C_susp, C_tire])


def performance_outputs(A_a, B_a):
    """
    Variáveis usadas para avaliar os resultados, z = Cz x_a + Dz F (12):
        z[0:3]  acelerações vertical, de rolagem e de arfagem   (conforto; dependem de F)
        z[3]    ângulo de rolagem                                (nivelamento)
        z[4:8]  compressões da suspensão                         (batentes)
        z[8:12] compressões do pneu                              (aderência)
    """

    C_roll = np.zeros((1, 18))
    C_roll[0, 1] = 1.0
    C_susp, C_tire = _susp_tire_rows()
    Cz = np.vstack([A_a[7:10, :], C_roll, C_susp, C_tire])
    Dz = np.vstack([B_a[7:10, :], np.zeros((9, 4))])
    return Cz, Dz


def measurement_outputs(A_a, B_a):
    """
    Sensores y = Cy x_a + Dy F + v (13), IMU no CG:
        y[0]    z''            aceleração vertical da IMU (depende de F)
        y[1]    -g * phi       eixo lateral da IMU (y, direita): componente da gravidade quando a carroceria rola
        y[2]    +g * theta     eixo longitudinal (x): componente da gravidade quando ela arfa
        y[3:5]  phi', theta'   giroscópios da IMU
        y[5:9]  z_si - z_ui    sensores de deflexão da suspensão
        y[9:13] z_ri - z_si    lasers nos cantos: distância da carroceria até a pista
    O acelerômetro mede a aceleração menos a gravidade. Quando a carroceria inclina, parte
    da gravidade aparece nos seus eixos horizontais; essa é a única fonte do ângulo de
    rolagem absoluto, necessário para nivelar a carroceria. Os encoders das rodas medem só
    a rotação (não usados).
    FinalProject, p. 33 (sensores); Class 13, p. 4-5 (y = C x + D u + v).
    """

    T, I4 = corner_matrix(), np.eye(4)
    C_tilt = np.zeros((2, 18))
    C_tilt[0, 1], C_tilt[1, 2] = -p.g, p.g
    C_gyro = np.zeros((2, 18))
    C_gyro[0, 8], C_gyro[1, 9] = 1.0, 1.0
    C_susp, _ = _susp_tire_rows()
    C_laser = np.hstack([-T, np.zeros((4, 4)), np.zeros((4, 7)), I4])
    Cy = np.vstack([A_a[7:8, :], C_tilt, C_gyro, C_susp, C_laser])
    Dy = np.vstack([B_a[7:8, :], np.zeros((12, 4))])
    return Cy, Dy


# Perfis de pista sob as 4 rodas [DE, DD, TE, TD], em NED: z_r é a posição do solo,
# positiva para baixo, então uma lombada (solo subindo) tem z_r negativo (como no
# FinalProject, p. 24, em que a elevação do solo z_g é negativa).
# FinalProject, p. 34-35 (missão de teste: lombada; terreno irregular) e p. 2
# (objetivo secundário: corrigir a inclinação lateral da carroceria).
# ---------------------------------------------------------------------------
def bump_elevation(t, t0):
    """Lombada de meio cosseno, altura acima da pista (positiva para cima): (h/2)(1 - cos(2 pi s / L))."""

    s = p.V * (t - t0)
    on_bump = (s >= 0) & (s <= p.bump_length)
    return np.where(on_bump, p.bump_height / 2 * (1 - np.cos(2 * np.pi * s / p.bump_length)), 0.0)


def smooth_ramp(t, t0, duration):
    """Degrau suave de 0 (t <= t0) a 1 (t >= t0 + duration), em forma de meio cosseno."""

    s = np.clip((t - t0) / duration, 0.0, 1.0)
    return (1 - np.cos(np.pi * s)) / 2


def road_profile(t, scenario):
    """
    z_r (NED, positivo para baixo) com formato (len(t), 4). As rodas traseiras veem a pista
    (a + b)/V segundos depois.
    'bump': lombada transversal (vertical e arfagem)
    'bank': a pista sob as rodas esquerdas sobe e fica elevada (rolagem)
    """

    delay = (p.a + p.b) / p.V
    if scenario == 'bump':
        front, rear = bump_elevation(t, p.bump_start), bump_elevation(t, p.bump_start + delay)
        return -np.stack([front, front, rear, rear], axis=1)
    if scenario == 'bank':
        front = p.bank_height * smooth_ramp(t, p.bank_start, p.bank_ramp_time)
        rear = p.bank_height * smooth_ramp(t, p.bank_start + delay, p.bank_ramp_time)
        zero = np.zeros_like(t)
        return -np.stack([front, zero, rear, zero], axis=1)
    raise ValueError(f'unknown scenario: {scenario}')
