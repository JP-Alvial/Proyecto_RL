# Game of Life RL — ambiente Gymnasium y baselines

## Contenido

- `environments/environment.py`: núcleo Conway, sin dependencia de Gymnasium.
- `environments/gym_wrapper.py`: wrapper Gymnasium con `reset`, `step` y render.
- `tests/test_conway_rules.py`: pruebas de Block, Blinker y reglas básicas.
- `tests/test_gymnasium.py`: verificador Gymnasium, semillas, espacios y render RGB.
- `experiments/baseline.py`: compara agente aleatorio y política sin intervención.
- `experiments/visualize_episode.py`: visualización interactiva con Matplotlib.

## Instalación

Desde la carpeta raíz del proyecto:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecutar pruebas

```bash
pytest -q
```

## Ejecutar comparación de baselines

```bash
python -m experiments.baseline \
  --episodes 200 \
  --grid-size 10 \
  --density 0.2 \
  --max-generations 100 \
  --seed 42
```

Se generan:

- `results/baseline_results.csv`
- `results/reward_vs_episode.png`

La gráfica superior muestra el retorno acumulado por episodio y su media móvil.
La inferior muestra la recompensa media por generación.

## Visualizar un episodio

```bash
python -m experiments.visualize_episode --policy random
python -m experiments.visualize_episode --policy no_intervention
```

## Definición del problema actual

- Estado: matriz binaria `N x N`.
- Acciones: `N*N` acciones para activar una celda y una acción no-op.
- Intervención: la celda seleccionada se activa antes de calcular la siguiente generación.
- Recompensa: densidad de células vivas después de evolucionar.
- `terminated`: extinción.
- `truncated`: se alcanzó el máximo de generaciones sin extinción.
- Fronteras: toroidales (los bordes opuestos son vecinos).

## Interpretación de los baselines

- `random`: selecciona uniformemente entre todas las acciones, incluida no-op.
- `no_intervention`: siempre selecciona no-op.

Ambos reciben la misma semilla de estado inicial para cada número de episodio.
La política aleatoria usa un generador separado para sus acciones.

## Nota metodológica

La recompensa es densidad instantánea. El retorno del episodio es la suma de
esas densidades a lo largo de las generaciones. Por ello, los episodios más
largos pueden acumular mayor retorno. Conviene analizar también `mean_reward_per_step`,
`episode_length` y `final_density`, que se guardan en el CSV.

La implementación conserva la decisión del código de partida: una acción puede
activar una celda cada generación, pero no puede apagarla directamente.


## DQN con Stable-Baselines3

Instalar:

```bash
pip install -r requirements.txt
```

Prueba rápida:

```bash
python -m experiments.train_dqn --total-timesteps 20000 \
  --grid-size 5 --density 0.2 --max-generations 50 \
  --eval-freq 2000 --eval-episodes 3
```

Experimento inicial más largo:

```bash
python -m experiments.train_dqn --total-timesteps 200000 \
  --grid-size 10 --density 0.2 --max-generations 100 --seed 42
```

Evaluar el mejor modelo:

```bash
python -m experiments.evaluate_dqn \
  --model results/dqn/models/best/best_model.zip \
  --episodes 30 --grid-size 10 --density 0.2 --max-generations 100
```

Visualizar episodios:

```bash
python -m experiments.evaluate_dqn \
  --model results/dqn/models/best/best_model.zip \
  --episodes 3 --grid-size 10 --render
```

DQN usa `MlpPolicy`: aplana la matriz N×N y estima Q para las N² acciones de
activación y la acción no-op. Es una primera línea base, no una CNN.

Salidas: modelo final, mejor modelo según evaluación, monitor CSV, evaluaciones
periódicas, gráfica de retorno por episodio y gráfica de evaluación vs timesteps.

Al evaluar, usa el mismo tamaño de tablero y configuración de acciones que en
entrenamiento. Compara retorno junto con recompensa media por paso, duración y
densidad final: el retorno acumulado favorece episodios más largos.

## Links y referencias

<https://medium.com/@nicolasgeisbacher/the-game-of-life-reinforcement-learning-ai-d9d712ddbde2>
<https://arxiv.org/pdf/2009.01398>
<https://github.com/gabstoyanova/Game-Of-Life-Project/tree/master>
<https://www.scirp.org/journal/paperinformation?paperid=49054>
<https://medium.com/@tomgrek/evolving-game-of-life-neural-networks-chaos-and-complexity-94b509bc7aa8>
<https://github.com/lkwilson/Conways-Game-Of-Life-AI>
<https://github.com/gabstoyanova/Game-Of-Life-Project>
