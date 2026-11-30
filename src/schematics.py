"""
Figuras esquemáticas do relatório, desenhadas com
formas simples do matplotlib:
    model_figure()          vista lateral (plano de arfagem) e vista traseira (plano de rolagem) do modelo
    block_diagram_figure()  malha fechada com o controlador LQG
FinalProject, p. 8-9 e 15 (carroceria, rolagem e arfagem), 19-20 (suspensão);
Class 14, p. 10 (compensador LQG).

Executar:   python schematics.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle, Wedge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'input'))   # parameters.py fica em input/

import figures as fg
from figures import TEXT_WIDTH

INK = '#2b2b2b'
BODY_FILL = '#dce8f7'      # azul claro: massa suspensa
WHEEL_FILL = '#e6e6e6'     # cinza claro: massas não suspensas
ACT_FILL = '#fbe0d4'       # laranja claro: atuadores / controlador
LW = 1.0


# Elementos mecânicos (verticais, de y0 a y1, centrados em x)
# ---------------------------------------------------------------------------
def spring(ax, x, y0, y1, w=0.06, n=5):
    lead = 0.18 * (y1 - y0)
    ys = np.linspace(y0 + lead, y1 - lead, 2 * n + 1)
    xs = x + w * np.array([0] + [(-1)**i for i in range(1, 2 * n)] + [0])
    ax.plot([x, x], [y0, y0 + lead], color=INK, lw=LW)
    ax.plot(xs, ys, color=INK, lw=LW)
    ax.plot([x, x], [y1 - lead, y1], color=INK, lw=LW)


def damper(ax, x, y0, y1, w=0.05):
    h = y1 - y0
    cup_bottom, cup_top, piston = y0 + 0.25 * h, y0 + 0.70 * h, y0 + 0.55 * h
    ax.plot([x, x], [y0, cup_bottom], color=INK, lw=LW)                         # haste inferior
    ax.plot([x - w, x - w, x + w, x + w], [cup_top, cup_bottom, cup_bottom, cup_top],
            color=INK, lw=LW)                                                  # cilindro
    ax.plot([x - 0.7 * w, x + 0.7 * w], [piston, piston], color=INK, lw=LW)    # pistão
    ax.plot([x, x], [piston, y1], color=INK, lw=LW)                            # haste superior


def actuator(ax, x, y0, y1, w=0.06):
    h = y1 - y0
    ax.plot([x, x], [y0, y0 + 0.3 * h], color=INK, lw=LW)
    ax.add_patch(Rectangle((x - w, y0 + 0.3 * h), 2 * w, 0.4 * h, facecolor=ACT_FILL,
                           edgecolor=INK, lw=LW))
    ax.plot([x, x], [y0 + 0.7 * h, y1], color=INK, lw=LW)
    ax.annotate('', xy=(x, y0 + 0.66 * h), xytext=(x, y0 + 0.34 * h),
                arrowprops=dict(arrowstyle='<->', color=INK, lw=0.8, shrinkA=0, shrinkB=0))


def ground(ax, x0, x1, y=0.0):
    ax.plot([x0, x1], [y, y], color=INK, lw=LW)
    for xh in np.arange(x0, x1, 0.12):
        ax.plot([xh, xh - 0.08], [y, y - 0.08], color=INK, lw=0.6)


def corner(ax, x, labels=True):
    """Pneu + massa não suspensa + suspensão (mola, amortecedor, atuador) na posição horizontal x."""

    y_wheel0, y_wheel1, y_body = 0.55, 0.85, 1.75
    spring(ax, x, 0.0, y_wheel0, w=0.05, n=3)                                       # pneu
    ax.add_patch(Rectangle((x - 0.32, y_wheel0), 0.64, y_wheel1 - y_wheel0,
                           facecolor=WHEEL_FILL, edgecolor=INK, lw=LW))             # massa não suspensa
    spring(ax, x - 0.22, y_wheel1, y_body)
    damper(ax, x, y_wheel1, y_body)
    actuator(ax, x + 0.22, y_wheel1, y_body)
    if labels:
        ax.text(x, (y_wheel0 + y_wheel1) / 2, '$m_u$', ha='center', va='center', fontsize=8)
        ax.text(x + 0.09, 0.27, '$k_t$', ha='left', va='center', fontsize=8)
        ax.text(x - 0.30, 1.30, '$k_s$', ha='right', va='center', fontsize=8)
        ax.text(x + 0.30, 1.30, '$F_i$', ha='left', va='center', fontsize=8)
        ax.text(x + 0.05, 1.60, '$c_s$', ha='left', va='center', fontsize=7)


def cg_marker(ax, x, y, r=0.07):
    """Símbolo clássico de centro de gravidade (círculo com dois quadrantes preenchidos)."""

    ax.add_patch(Circle((x, y), r, facecolor='white', edgecolor=INK, lw=LW, zorder=5))
    ax.add_patch(Wedge((x, y), r, 0, 90, facecolor=INK, zorder=6))
    ax.add_patch(Wedge((x, y), r, 180, 270, facecolor=INK, zorder=6))


def dimension(ax, x0, x1, y, text):
    ax.annotate('', xy=(x0, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle='<->', color=INK, lw=0.7, shrinkA=0, shrinkB=0))
    ax.text((x0 + x1) / 2, y + 0.04, text, ha='center', va='bottom', fontsize=8)


def rotation_arrow(ax, x, y, r, text, clockwise):
    """Arco acima de (x, y) entre 30 e 150 graus, com a ponta indicando o sentido positivo."""

    ax.add_patch(Arc((x, y), 2 * r, 2 * r, theta1=30, theta2=150, color=INK, lw=0.9))
    t = np.deg2rad(30 if clockwise else 150)
    tip = np.array([x + r * np.cos(t), y + r * np.sin(t)])
    tangent = np.array([np.sin(t), -np.cos(t)]) * (1 if clockwise else -1)
    ax.annotate('', xy=tip + 0.03 * tangent, xytext=tip,
                arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.9, mutation_scale=8))
    ax.text(tip[0] + (0.06 if clockwise else -0.06), tip[1] + 0.02, text,
            ha='left' if clockwise else 'right', va='bottom', fontsize=9)


def axes_triad(ax, x, y, horizontal_label):
    """Pequeno triedro NED: eixo horizontal para a direita, eixo z para baixo."""

    for dx, dy, label, ha, va in [(0.4, 0.0, horizontal_label, 'left', 'center'),
                                  (0.0, -0.4, '$z$', 'center', 'top')]:
        ax.annotate('', xy=(x + dx, y + dy), xytext=(x, y),
                    arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.8, mutation_scale=7))
        ax.text(x + dx * 1.15, y + dy * 1.12, label, ha=ha, va=va, fontsize=8)


def body_and_coordinates(ax, x0, x1, y_cg, angle_label, clockwise, body_text, x_text):
    ax.add_patch(Rectangle((x0, 1.75), x1 - x0, 0.32, facecolor=BODY_FILL, edgecolor=INK, lw=LW))
    cg_marker(ax, 0.0, y_cg)
    # deslocamento vertical z: positivo para baixo (NED)
    ax.annotate('', xy=(0.0, y_cg - 0.6), xytext=(0.0, y_cg),
                arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.9, mutation_scale=8))
    ax.text(0.05, y_cg - 0.55, '$z$', fontsize=9, ha='left', va='center')
    rotation_arrow(ax, 0.0, y_cg, 0.30, angle_label, clockwise)
    ax.text(x_text, y_cg, body_text, ha='center', va='center', fontsize=8)


# Figura 1: modelo
# ---------------------------------------------------------------------------
def model_figure():
    fig, (ax_side, ax_rear) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 3.0),
                                           gridspec_kw={'width_ratios': [1.55, 1.0]})
    y_cg = 1.91

    # Vista lateral: x para a frente (para a direita), z para baixo; y sai da página (para o
    # leitor), então theta > 0 (frente para cima) é anti-horário aqui.
    x_rear, x_front = -1.4, 1.2
    ground(ax_side, -2.0, 1.9)
    body_and_coordinates(ax_side, -1.85, 1.65, y_cg, r'$\theta$', False, 'carroceria: $m$, $J_{yy}$', -0.75)
    corner(ax_side, x_rear)
    corner(ax_side, x_front, labels=False)
    for x in (x_rear, x_front):                       # posição da pista z_r, positiva para baixo
        ax_side.annotate('', xy=(x, -0.35), xytext=(x, 0.0),
                         arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.8, mutation_scale=7))
    ax_side.text(x_rear + 0.05, -0.25, '$z_{r3}$', fontsize=8, va='center')
    ax_side.text(x_front + 0.05, -0.25, '$z_{r1}$', fontsize=8, va='center')
    axes_triad(ax_side, -1.95, 2.95, '$x$')
    dimension(ax_side, x_rear, 0.0, 2.45, '$b$')
    dimension(ax_side, 0.0, x_front, 2.45, '$a$')
    ax_side.text(x_rear, -0.55, 'traseira', ha='center', va='top', fontsize=8)
    ax_side.text(x_front, -0.55, 'dianteira', ha='center', va='top', fontsize=8)
    ax_side.annotate('', xy=(1.95, 2.85), xytext=(1.45, 2.85),
                     arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.9, mutation_scale=8))
    ax_side.text(1.7, 2.9, 'sentido de movimento', ha='center', va='bottom', fontsize=7)
    ax_side.set_title('Vista lateral (plano de arfagem), NED', fontsize=9)

    # Vista traseira: leitor atrás do carro, então o lado esquerdo do carro fica à esquerda e
    # y (para a direita) aponta para a direita; x entra na página, então phi > 0 (lado
    # direito para baixo) é horário aqui.
    x_left, x_right = -1.0, 1.0
    ground(ax_rear, -1.5, 1.5)
    body_and_coordinates(ax_rear, -1.35, 1.35, y_cg, r'$\phi$', True, '$J_{xx}$', -0.6)
    axes_triad(ax_rear, -1.45, 2.95, '$y$')
    corner(ax_rear, x_left, labels=False)
    corner(ax_rear, x_right, labels=False)
    dimension(ax_rear, x_left, 0.0, 2.45, '$E$')
    dimension(ax_rear, 0.0, x_right, 2.45, '$E$')
    ax_rear.text(x_left, -0.55, 'esquerda', ha='center', va='top', fontsize=8)
    ax_rear.text(x_right, -0.55, 'direita', ha='center', va='top', fontsize=8)
    ax_rear.set_title('Vista traseira (plano de rolagem), NED', fontsize=9)

    for ax in (ax_side, ax_rear):
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_ylim(-0.75, 3.15)
    fig.tight_layout()
    return fig


# Figura 2: diagrama de blocos da malha fechada com LQG
# ---------------------------------------------------------------------------
def _box(ax, x0, x1, y, text, fill='white', h=0.8):
    ax.add_patch(FancyBboxPatch((x0, y - h / 2), x1 - x0, h, boxstyle='round,pad=0.02,rounding_size=0.08',
                                facecolor=fill, edgecolor=INK, lw=LW, zorder=3))
    ax.text((x0 + x1) / 2, y, text, ha='center', va='center', fontsize=8, zorder=4)


def _arrow(ax, points, label=None, label_pos=None, ha='center', va='bottom'):
    """Linha poligonal com ponta de seta no último ponto."""
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color=INK, lw=LW, zorder=2)
    ax.annotate('', xy=points[-1], xytext=points[-2],
                arrowprops=dict(arrowstyle='-|>', color=INK, lw=LW, mutation_scale=9,
                                shrinkA=0, shrinkB=0), zorder=2)
    if label:
        ax.text(*label_pos, label, ha=ha, va=va, fontsize=8)


def block_diagram_figure():
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 2.4))
    y = 2.0
    # Área do controlador (LQG)
    ax.add_patch(FancyBboxPatch((5.45, 0.55), 4.3, 2.1, boxstyle='round,pad=0.02,rounding_size=0.1',
                                facecolor=ACT_FILL, edgecolor='none', alpha=0.5, zorder=1))
    ax.text(9.7, 0.62, 'Controlador LQG', ha='right', va='bottom', fontsize=8, style='italic')

    _box(ax, 0.0, 1.0, y, 'Pista\n(4 alturas)')
    _box(ax, 1.5, 2.6, y, 'Carro\n(7 GDL)', fill=BODY_FILL)
    _box(ax, 3.05, 4.85, y, 'Sensores (13):\nIMU, deflexão,\nlasers', h=0.95)
    ax.add_patch(Circle((5.2, y), 0.11, facecolor='white', edgecolor=INK, lw=LW, zorder=3))
    ax.text(5.2, y, '+', ha='center', va='center', fontsize=8, zorder=4)
    _box(ax, 5.6, 7.05, y, 'Filtro de\nKalman')
    _box(ax, 8.4, 9.5, y, 'Ganho LQR\n$-K$')
    _box(ax, 7.2, 8.2, 1.05, r'$\int \hat{\phi}\,dt$', h=0.55)

    _arrow(ax, [(1.0, y), (1.5, y)], '$z_r$', (1.25, y + 0.05))
    _arrow(ax, [(2.6, y), (3.05, y)], '$x$', (2.82, y + 0.05))
    _arrow(ax, [(4.85, y), (5.09, y)])
    _arrow(ax, [(5.2, 2.75), (5.2, y + 0.11)], 'ruído $v$', (5.27, 2.62), ha='left', va='center')
    _arrow(ax, [(5.31, y), (5.6, y)], '$y$', (5.45, y + 0.05))
    _arrow(ax, [(7.05, y), (8.4, y)], r'$\hat{x}$', (7.3, y + 0.05))
    _arrow(ax, [(7.7, y), (7.7, 1.05 + 0.275)], r'$\hat{\phi}$', (7.75, 1.55), ha='left', va='center')
    _arrow(ax, [(8.2, 1.05), (8.95, 1.05), (8.95, y - 0.4)], '$x_I$', (8.55, 1.1))
    # Forças de volta ao carro (e à predição do filtro de Kalman)
    _arrow(ax, [(9.5, y), (9.9, y), (9.9, 0.25), (2.05, 0.25), (2.05, y - 0.4)],
           '$F$ (4 forças dos atuadores)', (4.0, 0.3))
    _arrow(ax, [(6.4, 0.25), (6.4, y - 0.4)])

    ax.set_xlim(-0.1, 10.1)
    ax.set_ylim(0.0, 2.9)
    ax.set_aspect('equal')
    ax.axis('off')
    return fig


if __name__ == '__main__':
    fg.apply_style()
    print('Figure saved to', fg.save(model_figure(), 'schematic_model'))
    print('Figure saved to', fg.save(block_diagram_figure(), 'schematic_block_diagram'))
