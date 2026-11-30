"""
Parâmetros do projeto.

Os valores do veículo e dos sensores foram fornecidos pelo professor.

Referencial: NED - x para a frente, y para a direita, z para baixo.
"""
import numpy as np

# Veículo
# ---------------------------------------------------------------------------
# FinalProject, p. 15 (carroceria), p. 22-23 (suspensão), p. 30-31 (lista de parâmetros)
m_total = 1260.0        # [kg]      massa total do veículo
m_u = 40.0              # [kg]      massa não suspensa de cada canto (conjunto roda + suspensão)
m = m_total - 4 * m_u   # [kg]      massa suspensa (carroceria) = 1100 kg
J_xx = 350.0            # [kg.m^2]  inércia de rolagem (professor: entre 300 e 400)
J_yy = 1450.0           # [kg.m^2]  inércia de arfagem (professor: entre 1400 e 1500)

# O veículo tem 3,5 m x 1,8 m. Como no modelo 3D dos slides (FinalProject, p. 9 e 15), as
# suspensões ficam nos cantos da carroceria plana: a + b = 3,5 m e 2E = 1,8 m.
# O CG é incerto, mas mais perto da frente (motor dianteiro): adota-se a = 1,6 m.
a = 1.6           # [m]      CG ao eixo dianteiro (escolha deste trabalho)
b = 1.9           # [m]      CG ao eixo traseiro (3,5 - a)
E = 0.9           # [m]      meia bitola (1,8 / 2)
k_s = 30000.0     # [N/m]    rigidez da suspensão, igual nos 4 cantos
c_s = 3000.0      # [N.s/m]  amortecimento da suspensão, igual nos 4 cantos
k_t = 112500.0    # [N/m]    rigidez do pneu (professor: entre 100000 e 125000)
g = 9.81          # [m/s^2]
# A altura informada (60 cm do centro do carro ao ponto mais baixo da roda) não entra no
# modelo vertical linearizado: os deslocamentos são medidos a partir do equilíbrio.

# Compressão estática do pneu em cada eixo. Se o pneu se estende mais do que isso (sua
# compressão a partir do equilíbrio fica abaixo de -estática), a roda perde contato com o
# solo. As rodas dianteiras carregam mais peso (CG mais perto delas).
static_tire_deflection_front = (m * b / (a + b) / 2 + m_u) * g / k_t   # ~0,0295 m
static_tire_deflection_rear = (m * a / (a + b) / 2 + m_u) * g / k_t    # ~0,0254 m


# Controle digital
# ---------------------------------------------------------------------------
# Class 04, p. 35-45 (discretização, segurador de ordem zero); Class 12, p. 3
# A IMU roda a 100 Hz: o filtro de Kalman e o controlador rodam
# na mesma taxa, e todos os sensores são lidos nesse instante.
Ts = 0.01         # [s] período de amostragem (100 Hz)


# Cenários de teste
# ---------------------------------------------------------------------------
# FinalProject, p. 34-35 (missão de teste: lombada, terreno irregular) e
# p. 2 (objetivo secundário: corrigir a inclinação lateral da carroceria)
V = 5.0                 # [m/s] velocidade do veículo (18 km/h)
bump_height = 0.05      # [m]   lombada transversal (perfil de meio cosseno)
bump_length = 1.0       # [m]
bump_start = 0.2        # [s]   instante em que as rodas dianteiras chegam à lombada
bank_height = 0.05      # [m]   o solo sob as rodas esquerdas sobe 5 cm
bank_ramp_time = 1.0    # [s]
bank_start = 0.5        # [s]
t_final = 6.0           # [s]   duração da simulação


# LQR: regra de Bryson (valor máximo aceitável de cada variável)
# ---------------------------------------------------------------------------
# Class 10, p. 33 (regra de Bryson: q_i = 1/x_max^2, r_i = 1/u_max^2);
# exemplo resolvido na Class 10, p. 38
# O conforto é ponderado pela velocidade da carroceria (um estado): velocidade menor
# significa carroceria mais calma. A aceleração é usada só para avaliar os resultados.
vel_max = 0.03            # [m/s]   velocidade vertical da carroceria (conforto), na escala dos cantos
wheel_vel_max = 1.0       # [m/s]   velocidade vertical da roda (só no quarto de carro; limite folgado)
susp_max = 0.08           # [m]     curso da suspensão (batentes)
tire_max = 0.01           # [m]     compressão do pneu (cerca de 1/3 da estática: margem de aderência)
force_max = 500.0         # [N]     força "aceitável" do atuador no sentido de Bryson (não é a
#                                   saturação do atuador, que não é conhecida). Um valor menor deixa
#                                   o LQR mais suave: menos ruído chega aos atuadores e o LQG fica
#                                   mais robusto.
roll_max = np.deg2rad(1.0)        # [rad]   ângulo de rolagem (nivelamento)
roll_int_max = np.deg2rad(0.5)    # [rad.s] integral do ângulo de rolagem (ação integral)
#                                   Class 11, p. 17-19 (peso Q_i do termo integral)


# Modelo da pista usado pelo controlador e pelo filtro de Kalman
# ---------------------------------------------------------------------------
#     z_r' = -road_alpha * z_r + w      (w: ruído branco, um por roda)
# road_alpha > 0 torna estáveis os estados da pista (necessário para a equação de Riccati,
# já que os atuadores não alteram a pista). Constante de tempo 1/road_alpha = 2 s.
# Class 12, p. 42-43 (a DARE tem solução se (A, B) é estabilizável);
# Class 06, p. 69-72 (estabilizabilidade: os modos não controláveis devem ser estáveis)
road_alpha = 0.5          # [1/s]

# Sensores: desvio-padrão do ruído em cada amostra (folhas de dados dos sensores)
# ---------------------------------------------------------------------------
# FinalProject, p. 33 (sensores disponíveis);
# Class 13, p. 4-5 (ruído de medição v_k; sua covariância é R_v)
# IMU Xsens MTi-G-710: a folha de dados dá a densidade espectral do ruído. A variância é a
# integral da densidade espectral na banda (Class 17, p. 3); com amostragem a 100 Hz, a banda
# vai até 1/(2 Ts) = 50 Hz, logo  sigma = densidade * sqrt(1 / (2 Ts)).
accel_noise_density = 60e-6 * g                             # [m/s^2/sqrt(Hz)] 60 ug/sqrt(Hz)
gyro_noise_density = np.deg2rad(0.01)                       # [rad/s/sqrt(Hz)] 0,01 graus/s/sqrt(Hz)
sigma_accel = accel_noise_density * np.sqrt(1 / (2 * Ts))   # [m/s^2] ~0,0042 (todos os eixos)
sigma_gyro = gyro_noise_density * np.sqrt(1 / (2 * Ts))     # [rad/s] ~0,0012
# Lasers Acuity AR500: o ruído aleatório é a resolução da folha de dados. A linearidade
# (0,10% e 0,15% da faixa) é um erro sistemático, quase constante, e não ruído branco.
sigma_susp = 0.05e-3  # [m] deflexão da suspensão, AR500-500 (resolução: 0,01% de 500 mm)
sigma_laser = 0.2e-3  # [m] distância do canto ao solo, AR500-1000 (resolução: 0,02% de 1000 mm)
noise_seed = 0        # semente aleatória fixa: o mesmo ruído em todas as execuções


# Filtro de Kalman: covariâncias dos ruídos R_w e R_v
# ---------------------------------------------------------------------------
# Class 13, p. 4-5 (ruído de processo w_k com covariância R_w; ruído de medição
# v_k com covariância R_v)
sigma_road_vel = 0.5      # [m/s] velocidade da pista, tratada como ruído branco de processo
# A força real do atuador pode diferir da comandada. Essa incerteza aparece nas duas
# equações do modelo x[k+1] = A x + B u + w,  y = C x + D u + v:
#   via B (ela move o carro)           -> soma B diag(sigma_force^2) B' a R_w
#   via D (o acelerômetro a percebe)   -> soma D diag(sigma_force^2) D' a R_v
# Sem ela, o LQG ficava instável com poucos % de erro de ganho do atuador (Step 4).
# Class 14, p. 11 (o LQG não mantém a robustez do LQR)
sigma_force = 1000.0      # [N]