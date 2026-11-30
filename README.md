# Suspensão ativa: controle LQR e LQG (filtro de Kalman)

Trabalho final de Introduction to Optimal and Robust Control, UFES, 2026/2.

Modelo do carro completo (deslocamento vertical, rolagem, arfagem e 4 rodas) com um atuador
de força ativo em cada canto, usando referencial NED (x para a frente, y para a direita,
z para baixo).
Controladores: passivo (referência), LQR discreto com medição ideal dos estados e LQG
discreto (filtro de Kalman estacionário + o mesmo ganho do LQR) usando os sensores do
veículo (IMU, sensores de deflexão da suspensão e lasers nos cantos) com ruído. Os dois
controladores ativos têm ação integral no ângulo de rolagem para nivelar a carroceria numa
pista inclinada.

## Escopo

1. Modelagem do problema de controle
2. LQR supondo medição ideal dos estados
3. LQG (LQR + filtro de Kalman) com ruído de medição e perturbações
4. Comparação dos controladores no modelo de projeto

## Estrutura do repositório

```
requirements.txt           pacotes Python
input/parameters.py        todos os parâmetros (veículo, cenários, pesos do LQR, sensores)
src/                       cinco steps + módulos base
output/                    figuras (geradas pelos steps e usadas pelo relatório)
report/                    relatório (main.tex)
```

## Como executar

```
pip install -r requirements.txt

python src/step01_quarter_car.py      # ... até src/step05_comparison.py

python src/schematics.py              # opcional: dois esquemas que aparecem no relatório
```

Cada step imprime os seus resultados e salva as suas figuras em `output/`.

O `main.tex` usa essas figuras do output. Para compilar o relatório novamente, use qualquer editor de LateX.

## Steps

Os passos foram criados mais para uma construção didática e entendimento completo do problema.

| Script | Descrição |
|---|---|
| `step01_quarter_car.py` | quarto de carro: passiva vs. LQR discreto vs. LQG |
| `step02_full_car_lqr.py` | carro completo (7 GDL): LQR, estados da pista, ação integral para nivelar a carroceria |
| `step03_full_car_lqg.py` | carro completo: 13 sensores, filtro de Kalman e LQG |
| `step04_robustness.py` | o LQG perde a robustez do LQR a erros do atuador; corrigido pela escolha de R_w e R_v |
| `step05_comparison.py` | comparação final: domínio do tempo, qualidade da estimação, Bode, normas H2/H∞ |

## Módulos base

| Arquivo | Conteúdo |
|---|---|
| `input/parameters.py` | todos os parâmetros (veículo, cenários, pesos do LQR, sensores, filtro de Kalman) |
| `model.py` | modelo linear do carro completo, estados da pista, variáveis do LQR, saídas de desempenho e dos sensores, perfis de pista (lombada, pista inclinada) |
| `design.py` | discretização, LQR (regra de Bryson + ação integral), filtro de Kalman |
| `simulation.py` | simulação em malha fechada (sensores → filtro de Kalman → controle → carro) e métricas |
| `analysis.py` | malhas fechadas como sistemas LTI, teste de robustez, resposta em frequência, normas H2/H∞ (steps 4 e 5) |
| `figures.py` | figuras dos resultados (estilo e cores) |
| `schematics.py` | esquema do modelo e diagrama de blocos do LQG para o relatório |