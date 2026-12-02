# Gobernanza Descentralizada de Microrredes Energéticas y Movilidad (Smart Grid M2M)

Proyecto Final — *Topics in Computer Science* (UPC).  
Sistema multiagente abierto y descentralizado donde agentes autónomos heterogéneos equilibran generación renovable, almacenamiento y demanda de flotas de vehículos eléctricos (EV) bajo incertidumbre y observabilidad parcial.

## Integrantes
- **Raúl Nikolay Gutierrez Aranda** (`U20201F048`)
- **Leonardo Franco Gamboa Huilcaya** (`U202322950`)
- **Diego Eloy Quispe Palacin** (`U202012453`)

## Estructura del Proyecto
```text
smart_grid_mas/
├── app.py                  # Dashboard interactivo en tiempo real (Streamlit)
├── run_experiments.py      # Script de experimentación crítica (Fase IV) y generación de figuras IEEE
├── requirements.txt        # Dependencias de Python
├── src/
│   ├── mdp_pomdp.py        # Formalización <S, A, Z, T, O, R, gamma>, Value/Policy Iteration y QMDP Bayesiano
│   ├── agents.py           # Agentes heterogéneos (Generador, Batería, Estación, Flota EV) y Subasta Doble M2M
│   └── environment.py      # Simulador estocástico de la microrred
└── results/                # Tablas CSV, logs de ejecución y figuras PNG (300 DPI)
```

## Instalación
```bash
python -m venv venv
# En Windows:
venv\Scripts\activate
# En Linux/Mac:
source venv/bin/activate

pip install -r requirements.txt
```

## Ejecución
### 1. Lanzar la Simulación en Tiempo Real (Streamlit)
```bash
streamlit run app.py
```

### 2. Ejecutar los Experimentos y Generar Métricas/Figuras IEEE
```bash
python run_experiments.py
```
Los resultados se guardarán automáticamente en la carpeta `results/`.
