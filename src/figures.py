"""
Figuras do relatório.
Fonte do tipo Times (combina com o relatório em LaTeX), vírgula decimal e uma cor + estilo
de linha fixos por controlador.
"""

import locale
import os

import matplotlib.pyplot as plt
import numpy as np

import parameters as p

FIGURES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output')
TEXT_WIDTH = 6.3                      # [pol] página A4 com margens de 2,5 cm
GRAY, DARK = '#8a8984', '#52514e'

STYLE = {'passive':   dict(color='#2a78d6', linestyle='-',  label='Passiva'),
         'lqr':       dict(color='#eb6834', linestyle='--', label='LQR (estados ideais)'),
         'lqg':       dict(color='#1baf7a', linestyle='-.', label='LQG (filtro de Kalman)'),
         'lqr_noint': dict(color=GRAY, linestyle=':', label='LQR sem ação integral'),
         'lqg_plain': dict(color=GRAY, linestyle=':', label='LQG, $R_w$ sem incerteza do atuador')}


def apply_style():
    try:                                               # vírgula decimal nos eixos, se disponível
        locale.setlocale(locale.LC_NUMERIC, 'pt_BR.UTF-8')
        plt.rcParams['axes.formatter.use_locale'] = True
    except locale.Error:
        pass
    plt.rcParams.update({
        'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
        'font.size': 9, 'axes.labelsize': 9, 'legend.fontsize': 8,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'lines.linewidth': 1.4,
        'axes.grid': True, 'grid.color': '#dddddd', 'grid.linewidth': 0.6,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#555555',
        'legend.frameon': False, 'savefig.bbox': 'tight'})


def save(fig, name, folder=FIGURES_DIR):
    """Salva em PDF (gráfico vetorial, para o LaTeX) em output/, usado pelo relatório."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name + '.pdf')
    fig.savefig(path)
    plt.close(fig)
    return path


def style(name):
    """Estilo de linha (cor, tipo de linha e legenda) de um controlador."""
    return dict(STYLE[name])


def _tire_limit(ax, x_text):
    """Compressão do pneu abaixo de -estática significa que o pneu saiu do chão."""
    ax.axhline(-100 * p.static_tire_deflection_rear, color=GRAY, linestyle=':', linewidth=1)
    ax.text(x_text, -100 * p.static_tire_deflection_rear, 'perda de contato',
            ha='right', va='bottom', fontsize=7, color=DARK)


def bump_figure(time, road, res, names=('passive', 'lqr', 'lqg')):
    """Lombada: pista, acelerações vertical e de arfagem, compressão do pneu traseiro, forças."""
    fig, axes = plt.subplots(5, 1, figsize=(TEXT_WIDTH, 5.6), sharex=True)
    axes[0].plot(time, 100 * road[:, 0], color=GRAY, label='rodas dianteiras')
    axes[0].plot(time, 100 * road[:, 2], color=GRAY, linestyle='--', label='rodas traseiras')
    axes[0].legend(loc='lower right', ncol=2)
    for name in names:
        z = res[name]['z']
        axes[1].plot(time, z[:, 0], **style(name))
        axes[2].plot(time, z[:, 2], **style(name))
        axes[3].plot(time, 100 * z[:, 10], **style(name))   # pneu traseiro esquerdo: o crítico
    for name in [n for n in ('lqg', 'lqr') if n in names]:  # LQR por cima do LQG, mais ruidoso
        axes[4].plot(time, res[name]['F'][:, 2], **style(name))
    _tire_limit(axes[3], 3.0)
    # legenda dos controladores acima da figura, em uma linha
    fig.legend(*axes[1].get_legend_handles_labels(), loc='lower center',
               bbox_to_anchor=(0.5, 0.95), ncol=len(names))
    for ax, label in zip(axes, ['Pista $z_r$ [cm]', 'Acel. vertical\n[m/s²]', 'Acel. arfagem\n[rad/s²]',
                                'Compr. pneu\ntras. esq. [cm]', 'Força\ntras. esq. [N]']):
        ax.set_ylabel(label)
    axes[0].set_title('Referencial NED: z positivo para baixo (lombada = $z_r$ negativo)', fontsize=8, loc='left')
    axes[4].set_xlabel('Tempo [s]')
    axes[4].set_xlim(0, 3.0)
    fig.align_ylabels(axes)
    return fig


def bank_figure(time, road, res, names=('passive', 'lqr_noint', 'lqr')):
    """Pista inclinada: pista, ângulo de rolagem, força do atuador dianteiro esquerdo."""
    fig, axes = plt.subplots(3, 1, figsize=(TEXT_WIDTH, 4.6), sharex=True)
    axes[0].plot(time, 100 * road[:, 0], color=GRAY, label='rodas esquerdas')
    axes[0].plot(time, 100 * road[:, 1], color=GRAY, linestyle='--', label='rodas direitas')
    axes[0].legend(loc='center right')
    axes[0].set_title('Referencial NED: z positivo para baixo; rolagem > 0 abaixa o lado direito',
                      fontsize=8, loc='left')
    for name in names:
        axes[1].plot(time, np.rad2deg(res[name]['z'][:, 3]), **style(name))
    for name in [n for n in ('lqg', 'lqr') if n in names]:
        axes[2].plot(time, res[name]['F'][:, 0], **style(name))
    axes[1].legend(loc='center right')
    for ax, label in zip(axes, ['Pista $z_r$ [cm]', 'Ângulo de\nrolagem [°]', 'Força\ndiant. esq. [N]']):
        ax.set_ylabel(label)
    axes[2].set_xlabel('Tempo [s]')
    fig.align_ylabels(axes)
    return fig


def estimation_figure(time, bump_lqg, bank_lqg):
    """O que o filtro de Kalman estima (simulações do LQG final)."""
    true_style = dict(color=DARK, label='Verdadeiro')
    est_style = dict(color=STYLE['lqg']['color'], linestyle='--', label='Estimativa de Kalman')
    panels = [(bump_lqg, 7, 100, 'Vel. vertical\n[cm/s]',
               'Lombada: velocidade vertical da carroceria (não medida)', 2.0),
              (bump_lqg, 14, 100, 'Pista $z_r$\n[cm]',
               'Lombada: posição da pista sob a roda dianteira esquerda (não medida)', 2.0),
              (bank_lqg, 1, np.rad2deg(1), 'Ângulo de\nrolagem [°]',
               'Pista inclinada: ângulo de rolagem absoluto (não medido diretamente)', p.t_final)]
    fig, axes = plt.subplots(3, 1, figsize=(TEXT_WIDTH, 4.8))
    for ax, (res, i, k, ylabel, title, t_max) in zip(axes, panels):
        ax.plot(time, k * res['x'][:, i], **true_style)
        ax.plot(time, k * res['x_hat'][:, i], **est_style)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=8, loc='left')
        ax.set_xlim(0, t_max)
        ax.set_xlabel('Tempo [s]')
    axes[0].legend(loc='upper right', ncol=2)
    fig.align_ylabels(axes)
    fig.tight_layout()
    return fig


def frequency_response_figure(f, responses):
    """
    responses[name] = (acel. vertical / pista, pneu traseiro / pista, rolagem em graus / cm da pista esquerda),
    módulos para: mesma pista sob as 4 rodas (os dois primeiros) e pista subindo só à esquerda.
    """
    fig, axes = plt.subplots(3, 1, figsize=(TEXT_WIDTH, 6.0), sharex=True)
    for name, curves in responses.items():
        for ax, curve in zip(axes, curves):
            ax.loglog(f, curve, **STYLE[name])
    titles = ['Conforto: mesma altura da pista sob as 4 rodas',
              'Aderência: mesma altura da pista sob as 4 rodas',
              'Nivelamento: a pista sobe só sob as rodas esquerdas']
    labels = ['Acel. vertical / pista\n[(m/s²)/m]', 'Compr. pneu tras. / pista\n[m/m]',
              'Rolagem / pista esq.\n[°/cm]']
    f_body, f_wheel = 1.6, 8.7          # [Hz] modo vertical da carroceria e modo de roda (Step 2)
    for ax, title, label in zip(axes, titles, labels):
        ax.set_title(title, fontsize=8, loc='left')
        ax.set_ylabel(label)
        ax.axvline(f_body, color=GRAY, linewidth=0.8, linestyle=':')
        ax.axvline(f_wheel, color=GRAY, linewidth=0.8, linestyle=':')
    axes[0].text(f_body, axes[0].get_ylim()[1], ' carroceria', fontsize=7, va='top', color=DARK)
    axes[0].text(f_wheel, axes[0].get_ylim()[1], ' roda', fontsize=7, va='top', color=DARK)
    axes[0].legend(loc='lower right')
    axes[2].set_xlabel('Frequência [Hz]')
    fig.align_ylabels(axes)
    fig.tight_layout()
    return fig


def gain_error_figure(time, res, gain):
    """Velocidade vertical na lombada quando os atuadores reais dão `gain` x o comando."""
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 2.6))
    for name in ['lqg_plain', 'lqr', 'lqg']:
        ax.plot(time, 100 * res[name]['x'][:, 7], **STYLE[name])
    ax.set_ylim(-15, 15)
    ax.set_xlabel('Tempo [s]')
    ax.set_ylabel('Velocidade\nvertical [cm/s]')
    ax.set_title(f'Lombada com erro de ganho do atuador: força real = {gain:.2f} × comando'.replace('.', ','),
                 fontsize=8, loc='left')
    ax.legend(loc='upper right')
    return fig
