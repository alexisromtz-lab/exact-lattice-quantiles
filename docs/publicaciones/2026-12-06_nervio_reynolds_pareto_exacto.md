# El nervio de las citas: 666 caras, una simetría a medias y una capacidad exacta

**Módulos `H_ELQ_26` y `H_ELQ_27` · `v0.53.0` / `v0.54.0` · commit `01b21fd`**

Un calendario de citas parece un problema de horarios; debajo hay una geometría
discreta que se puede contar sin una sola aproximación.  Estos dos módulos miran
los mismos `229` grupos de conflicto de citas —`154` no triviales— desde tres
ángulos: qué forma tiene el grafo de acciones, cómo lo parte la simetría de las
tres posiciones y cuánta capacidad puede garantizar una política en el peor caso.
Todo se calcula con `int` y `fractions.Fraction`: cero `float`, cero red, cero
reloj.  Los números de abajo no son estimaciones; son los que devuelve el
certificado.

---

## 1. El grafo de acciones ya es el recubrimiento mínimo

Cada grupo de citas en conflicto define un grafo de acciones: dos clases están
conectadas cuando comparten un vector de transición.  `H_ELQ_26` demostró que el
recubrimiento mínimo de `H_ELQ_25` **es** exactamente el conjunto de cliques
maximales de ese grafo.  La consecuencia práctica es que el juego de cobertura no
necesita búsqueda: su valor es `1/k_g`, donde `k_g` es el tamaño de la cubierta
mínima, en los `229` grupos y con estrategias integrales.

La tabla por tamaño de grupo:

| citas | grupos | no triviales | `k_g` máximo |
| --- | --- | --- | --- |
| `3` | `20` | `12` | `3` |
| `4` | `64` | `39` | `7` |
| `5` | `145` | `103` | `18` |
| **total** | **`229`** | **`154`** | **`18`** |

---

## 2. El complejo de cliques: 666 caras y característica 666

`H_ELQ_27` pregunta qué *forma* tiene ese complejo.  La respuesta es sorprendente
por lo simple: los cliques maximales son **disjuntos dos a dos** y cubren cada
clase exactamente una vez.  El complejo no es una maraña; es una unión disjunta
de `666` símplices, uno por clique maximal.

Una unión disjunta de `m` símplices contractibles tiene:

- característica de Euler `χ = m`;
- Euler reducido `m − 1`;
- suma de Möbius `Σ_{F ≠ ∅} (−1)^{|F|} = −m`.

Sobre los `229` grupos eso da `666` cliques maximales, `678` caras (todas de
dimensión a lo sumo uno: `660` de tamaño uno y `6` de tamaño dos), `χ = 666`,
Euler reducido `437 = 666 − 229` y Möbius `−666`.  La identidad `χ = −Möbius` y la
relación `Euler reducido = χ − grupos` se cumplen en **cada** grupo, no solo en el
agregado:

| citas | grupos | maximales | caras | `χ` | Euler red. | Möbius | cliques por tamaño |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `3` | `20` | `38` | `42` | `38` | `18` | `−38` | `{1:36, 2:2}` |
| `4` | `64` | `152` | `154` | `152` | `88` | `−152` | `{1:151, 2:1}` |
| `5` | `145` | `476` | `482` | `476` | `331` | `−476` | `{1:473, 2:3}` |

La biyección `666 ↔ 666` es la del nervio consigo mismo: cada clique maximal es
un símplice contractible y aporta exactamente `+1` a la característica, así que
las `666` piezas disjuntas producen `χ = 666`.  Eso es lo que hace que el complejo
sea contable a mano.  El veredicto `helly = true` es vacuo en dimensión `1`, pero
se declara igual: no hay tríadas que violen la propiedad de Helly porque no hay
intersecciones triples.

---

## 3. La simetría `S_3`: un defecto pequeño y una componente nula

Las tres posiciones de las citas se pueden permutar.  `S_3` actúa sobre el atlas
de `211 × 64` permutando columnas, y el álgebra del grupo lo descompone en tres
representaciones irreducibles:

| componente | multiplicidad | dimensión | rango | norma al cuadrado | columnas soporte | órbitas soporte |
| --- | --- | --- | --- | --- | --- | --- |
| trivial | `20` | `20` | `10` | `246203960/3` | `50` | `14` |
| signo | `4` | `4` | `0` | `0` | `0` | `0` |
| estándar | `20` | `40` | `4` | `22402/3` | `15` | `5` |

Dos hechos exactos:

1. **La componente de signo es idénticamente nula.**  El atlas es invariante bajo
   `S_3` en el sentido más fuerte: `X Π_sign = 0`, rango `0`, norma `0`.  No hay
   ninguna parte antisimétrica.
2. **La asimetría se concentra en pocas órbitas.**  Las `64` secuencias se
   reparten en órbitas de tamaños `{1: 4, 3: 12, 6: 4}`.  El defecto de valor
   vive **solo en las `12` órbitas de tamaño tres**: `644` puntos sobre `159` de
   los `211` valores de `λ`, con defecto `12` en `λ = 0`, `0` en `λ = 1`, máximo
   `10`, e integral `2293` sobre la rejilla.  El representante descendente nunca
   es peor que el ascendente en las `16` órbitas no diagonales; gana estrictamente
   en `5`, y la diferencia acumulada `166718 − 164425 = 2293` coincide
   exactamente con el defecto integrado.

De los cinco generadores no triviales, `τ₁₂`, `τ₁₃`, `σ₁₂₃` y `σ₁₃₂` mueven el
valor en los `644` puntos; `τ₂₃` no mueve ninguno.  El defecto no es un efecto
genérico de permutar: es una asimetría concreta de la primera posición frente a
las otras dos.

Los proyectores de Reynolds son simétricos, idempotentes, ortogonales entre sí y
suman la identidad.  Sobre el atlas los rangos son `10 + 0 + 4 = 14` frente a un
rango total `11`, así que las imágenes se solapan en `3`: `rango_aditivo = false`.
La identidad de Parseval sí se cumple: `246203960/3 + 0 + 22402/3 = 82075454`, la
norma de Frobenius al cuadrado del atlas.

---

## 4. La capacidad minimax exacta: `5719838 / 45045`

`H_ELQ_27` cierra el juego primal-dual.  Para cada grupo, la cobertura mínima pesa
`k_g` y el empaquetamiento máximo también `k_g`.  La estrategia uniforme sobre la
cubierta garantiza cobertura al menos `1/k_g`; la uniforme sobre el empaquetamiento
garantiza carga a lo sumo `1/k_g`.  Ambos límites coinciden: la brecha es **cero**
y el valor es exactamente `1/k_g` en los `229` grupos, con estrategias integrales.

El histograma de `k_g` es

```
{1:75, 2:59, 3:29, 4:28, 5:11, 6:10, 7:6, 8:2, 9:3, 10:2, 11:1, 12:1, 13:1, 18:1}
```

Sumar `1/k_g` en orden **ascendente** de `k_g` produce la frontera de Pareto
cóncava y estrictamente creciente `C(m) = Σ_{i≤m} 1/k_i`, que acumula primero las
ganancias más baratas.  Sus puntos de ruptura son `14`, y el valor final es

```
C(229) = 5719838 / 45045 ≈ 126.98
```

que coincide con la masa armónica que ya había aparecido en `H_ELQ_26`.  Es una
capacidad *exacta*: un número racional, no una cota numérica.

---

## 5. Reproducirlo

Todo se genera desde un caso JSON neutro —sin precios, sin nombres, sin rutas— y
el paquete incluye el certificado, la hoja y un verificador autónomo.

```json
{
  "rotulo": "nervio_reynolds_pareto",
  "catalogo": [30, 45, 60, 90],
  "transicion": 10,
  "ventana": 180,
  "estaciones": [
    {"nombre": "corta", "catalogo": [30, 45]},
    {"nombre": "larga", "catalogo": [30, 60, 90]}
  ],
  "citas": [[30, 10, 60], [45, 20, 50], [60, 0, 40]],
  "politica": "reasignacion_minima"
}
```

```sh
# 1. Paquete con certificado de nervio, Reynolds y Pareto
PYTHONPATH=src python -m exact_lattice_quantiles.cli demand-receipt \
  --desde-json caso.json \
  --paquete-diagnostico --salida-dir pkg \
  --certificado-nervio-reynolds-pareto

# 2. Verificador autónomo (Python 3.9.6, sin importar el paquete)
cd pkg
/usr/bin/python3 verificar_nervio_reynolds_pareto_autonomo.py \
  CERTIFICADO_NERVIO_REYNOLDS_PARETO.json
# -> aceptado   (RC 0)
```

El verificador reconstruye la familia desde la cabecera y recalcula la partición
en cliques, los proyectores y rangos de Reynolds, la brecha primal-dual y la
frontera de Pareto.  Devuelve `0` con el certificado intacto y `1` ante un solo
byte cambiado o ante cualquier campo alterado con su `sha256` recalculado.

---

## 6. Qué es y qué no es

Es un resultado **local y honesto**: la partición por cliques maximales, la
descomposición de Reynolds y la capacidad `5719838/45045` se calculan sobre el
atlas calibrado de `211 × 64` de esta rejilla de tiempos, no sobre todas las
rejillas posibles.  No afirma unicidad de la silla, ni unimodularidad total del
sistema, ni una teoría general de calendarios.  Afirma algo más modesto y
verificable: en este modelo, la geometría de las citas se puede contar entera, y
el resultado se puede reproducir con un comando y un verificador de la biblioteca
estándar.

**Commit:** `01b21fd` (`v0.54.0`), rama `feat/coupled-lattices-capacity`.
