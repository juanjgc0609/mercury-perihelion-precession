# Mercury Perihelion Precession

Modelado y solución de la ecuación diferencial de la precesión del perihelio de Mercurio: deducción desde la métrica de Schwarzschild, existencia y unicidad, teoría de perturbaciones, plano de fase, integrales elípticas e integración numérica. El avance obtenido es de 42,98 segundos de arco por siglo.

Proyecto IV de Ecuaciones Diferenciales (111010C), Universidad del Valle, 2026-II.

**Grupo 03:** Marlen Zuleydy Cárdenas Benavides, Jordy Dimitry Castillo Jordán, Juan Esteban Aristizábal Jaramillo, Juan José Gordillo Córdoba.

## Contenido

| Archivo | Contenido |
|---|---|
| `informe.pdf`, `informe.tex` | Informe y su fuente |
| `precesion_perihelio.py` | Verificaciones simbólicas y numéricas, y generación de las figuras |
| `verificacion.txt`, `resultados.json` | Salida del programa |
| `simulador.html` | Simulador de coeficientes orbitales, Newton frente a Einstein; se abre en el navegador |
| `figuras/` | Figuras del informe |

## Ejecutar

```bash
pip install numpy scipy sympy mpmath matplotlib
python precesion_perihelio.py
```

Tarda alrededor de un minuto y reescribe `verificacion.txt`, `resultados.json` y las figuras.
