# Mighty Synthetic Data

Mighty Dataset artificial tiene un flujo científico de una tabla y el flujo de
tablas de prueba relacionadas. La misma ventana GTK y el comando
`mighty-mock-data` abren ambos. El trabajo se hace en el equipo local.

## Empezar

1. En **Dataset científico**, elegí una tabla, ajustá su importación y pulsá
   **Cargar y perfilar**. El perfil informa tipos inferidos, valores faltantes,
   duplicados, cardinalidad, atípicos y asociaciones. La vista previa aplica la
   selección de metadatos.
2. En **Metadatos**, seleccioná variables para cambiar en conjunto su tipo,
   tratamiento como identificadores o exclusión. Editá el JSON para configurar
   distribuciones, categorías ordenadas, códigos de faltantes, reglas y
   derivadas. Podés abrir o guardar configuraciones JSON o YAML.
3. En **Sintetizador**, elegí motor, semilla y cantidad de registros. La cópula
   gaussiana es el valor inicial. El muestreo independiente sirve como referencia.
   Los motores CTGAN y TVAE reconocen CPU y CUDA con sus dependencias opcionales.
   Abrí **Filtros y cuotas** para elegir una columna, una comparación y un
   valor. **Agregar filtro** limita las filas válidas. **Agregar cuota**
   reserva un porcentaje de filas para la condición. La lista permite quitar
   reglas y se sincroniza con el JSON de **Metadatos**.
4. En **Calidad y privacidad**, revisá el resumen de fidelidad, las métricas
   por variable, las coincidencias exactas y la utilidad predictiva si la
   solicitaste. Desde allí también podés previsualizar los registros, abrir
   el informe completo o ejecutar un benchmark.
   En **Exportación científica**, guardá los archivos con nombres nuevos. El
   informe HTML puede incluir gráficas si el entorno tiene Matplotlib.
5. La página **Simulación** permite usar esquemas sin datos originales, ejecutar
   Monte Carlo, introducir errores con un registro independiente e importar
   diccionarios de REDCap.

La cancelación se aplica en los puntos de control y antes de publicar cada
archivo. Una lectura o entrenamiento que esté dentro de una biblioteca puede
necesitar terminar su llamada antes de atender el pedido.

## CLI y Python

En Mighty, usá `mighty-synthetic`. Desde el repo, su equivalente es
`PYTHONPATH=app/personal python3 -m synthetic`. Para ver todas las opciones usá
`mighty-synthetic --help` y `mighty-synthetic <comando> --help`.

```bash
mighty-synthetic profile --input original.csv --output perfil.json
mighty-synthetic generate --input original.csv --output artificial.parquet \
    --model gaussian-copula --rows 10000 --seed 42 \
    --config metadatos.json --report calidad.html --save-model modelo.json
mighty-synthetic sample --fitted modelo.json --rows 10000 --output otra-corrida.parquet
mighty-synthetic validate --input original.csv --synthetic artificial.parquet \
    --output comparacion.json
mighty-synthetic benchmark --input original.csv --seeds 42 43 44 \
    --models gaussian-copula independent --prioritize mean_ks mean_joint_tv --output benchmark.json
mighty-synthetic generate-from-schema --schema escenario.json --seed 42 --output escenario.csv
mighty-synthetic simulate --config escenarios.json --seeds 42 43 44 --output monte-carlo.json
mighty-synthetic inject-errors --input artificial.parquet --config errores.json \
    --output defectos.csv --ledger errores-introducidos.json
mighty-synthetic redcap --dictionary diccionario.csv --rows 100 --output carga.csv \
    --config-output diccionario-traducido.json
```

```python
from pathlib import Path
from synthetic import describe, generate, read_table, write_table

original = read_table(Path("original.csv"), strings=["record_id"])
profile = describe(original)
result = generate(original, rows=1_000, engine="gaussian-copula", seed=42)
write_table(result.frame, Path("synthetic.parquet"))
print(result.report["quality"]["univariate"])
```

Con el Python científico de una instalación Mighty, agregá
`/usr/local/share/mighty/personal` a `PYTHONPATH` para importar desde un script
o notebook local. `fit` y `sample` permiten separar entrenamiento y generación.
`save_model` y `load_model` usan JSON de datos para los motores empíricos.

### Perfiles de importación

CSV, TSV y XLSX aceptan `--decimal` y `--strings` para conservar códigos con
ceros iniciales. Usá `--encoding` y `--separator` en texto, `--sheet` en
Excel, `--dates` y `--date-format` para fechas, y `--table` en SQLite.
JSON acepta arreglos de registros y objetos con esquema tabular. La exportación
a formatos de texto no conserva toda la información de tipos.
Parquet y Feather/Arrow conservan más información de tipos y fechas. Para XLSX,
convertí las fechas con zona a texto o a una fecha local sin zona. Los
lectores y escritores de SAV, DTA, SAS7BDAT y XPT requieren pyreadstat. La
escritura SAS7BDAT requiere una versión de pyreadstat que la ofrezca. El soporte de etiquetas y faltantes especiales depende del formato.

## Configuración científica

Para practicar con archivos ficticios, usá los ejemplos distribuidos en
`app/personal/scientific-examples` en el repositorio o
`/usr/local/share/mighty/personal/scientific-examples` en Mighty.

Los nombres de columnas en condiciones, derivadas y restricciones de generación
son los nombres internos previos a `output_name`. Los subgrupos, umbrales de
calidad y cuasi-identificadores se evalúan sobre las columnas publicadas.
`sensitive: true` o `exclude: true` omiten el campo del ajuste y la salida.
`kind: identifier` regenera valores únicos y excluye el original del modelo.
La detección de sensibilidad usa nombres y necesita revisión.

Ejemplo de metadatos para una tabla con `age`, `condition`, `score`, `weight`
y `height` en metros:

```json
{
  "columns": {
    "subject_id": {"kind": "identifier"},
    "age": {"kind": "discrete"},
    "score": {"missing_codes": [999, -99]},
    "condition": {"kind": "binary", "categories": [0, 1]},
    "bmi": {
      "derived": {"op": "divide", "args": [{"column": "weight"}, {"column": "height_squared"}], "precision": 2}
    },
    "height_squared": {"derived": {"op": "power", "args": [{"column": "height"}, 2]}}
  },
  "conditions": [{"column": "age", "op": "gt", "value": 65}],
  "quotas": [{"proportion": 0.3, "when": {"column": "condition", "value": 1}}],
  "constraints": [
    {"name": "MMSE", "type": "range", "column": "score", "min": 0, "max": 30, "action": "reject"}
  ],
  "thresholds": {"missing_delta": 0.1, "ks_statistic": 0.20},
  "subgroups": {"positive": {"column": "condition", "value": 1}}
}
```

En columnas importadas se admiten `description`, `dtype`, `kind`, `bounds`,
`categories`, `precision`, `missing_codes`, `output_name`, `sensitive`,
`exclude`, `derived`, `missing`, `method: "parametric"`, `distribution`
y `probabilities`. Para inferir un nuevo tipo de fecha desde texto, conviene
configurar el lector. Las categorías ordenadas se declaran con `kind: ordinal`
y un arreglo `categories` en orden. Los límites importados deben contener los
valores observados después de convertir códigos especiales a faltantes.

Una condición admite `column`, `op` y `value` u `other`. Los operadores son
`eq`, `ne`, `lt`, `le`, `gt`, `ge`, `in`, `missing` y `present`.
Combiná predicados con `all`, `any` y `not`. Cada cuota debe describir un
grupo disjunto y la suma de proporciones puede llegar a 1. Las fracciones se
redondean al distribuir los restos mayores. Con `max_batches` y `batch_size`
podés acotar la búsqueda de candidatos.

Las restricciones son `predicate` con `assert`, `required` con `column`,
`range`, `unique` con `columns` y `sequence` con `group`, `order_by`,
`column` y `strict` opcional. La acción es `reject`, `repair`, `warn` o
`stop`. Para reparar, declarás `set: {"campo": valor}` o una referencia
`{"column":"otro"}`. Las derivadas admiten operaciones aritméticas, agregados,
`days_between`, `age_years` y `classify` con `when`, `then` y `else`.
Las dependencias se ordenan y se rechazan ciclos.

### Esquema desde cero

```json
{
  "rows": 1000,
  "columns": {
    "subject_id": {"kind": "identifier"},
    "score": {"dtype": "Int64", "distribution": {"name": "binomial", "parameters": {"n": 30, "p": 0.7}}},
    "exposure": {"categories": ["control", "active"], "probabilities": [0.7, 0.3]},
    "response": {
      "distribution": {"name": "normal", "parameters": {"loc": 50, "scale": 8}},
      "conditional": [
        {"when": {"column": "exposure", "value": "active"},
         "draw": {"distribution": {"name": "normal", "parameters": {"loc": 55, "scale": 8}}}}
      ],
      "missing": {"mechanism": "mar", "rate": 0.1, "otherwise": 0.02,
                  "when": {"column": "exposure", "value": "active"}}
    }
  },
  "correlations": [["score", "response", 0.35]]
}
```

Distribuciones `normal`, `uniform`, `binomial`, `poisson`, `lognormal`,
`exponential`, `beta`, `gamma`, `negative-binomial` y `student-t`. Usá
`bounds` para truncar una distribución paramétrica y `constant` para un valor
fijo. Las correlaciones corresponden al espacio gaussiano latente. La descarga
de un modelo no forma parte de estos motores.

`missing` puede ser una proporción MCAR, o un objeto con `mechanism`, `rate`,
`when` y `otherwise`. MAR condiciona la ausencia a otros valores generados.
MNAR requiere que la condición incluya el valor latente del campo que se oculta.
En tablas importadas, abrí **Sintetizador → Datos faltantes** para configurar
los patrones. La cópula gaussiana intenta conservar por defecto qué campos
faltan juntos y cómo cambian esas combinaciones entre grupos.

- `conditional` estima patrones conjuntos por grupo. La selección automática
  usa una variable categórica o discreta completa con evidencia de diferencias.
  Podés indicar una o más columnas con `engine_options.missing_by`, por ejemplo
  `["subtipo", "centro"]`. Los grupos con menos de 30 filas usan el patrón global.
  El límite se ajusta con `missing_group_min_rows`.
- `joint` aplica combinaciones de faltantes de toda la tabla.
- `marginal` conserva tasas separadas por campo y es el valor inicial del
  motor independiente.
- `complete` genera registros completos cuando hay valores observados
  disponibles para cada campo.

**Calidad y privacidad** muestra qué columnas se usaron, la cobertura del
ajuste y las diferencias de tasas entre la referencia y lo generado. La
alternativa por grupo agrupa por valores observados de columnas completas.

### Ensayos, escenarios y REDCap

- Para Monte Carlo, agregá `scenarios` con configuraciones nombradas y
  `summaries` con salidas numéricas a resumir entre semillas. Con una tabla
  original, `modifications` acepta cambios por columna con `when` opcional y
  `value` o `scale` y `shift`; las cuotas permiten cambiar prevalencias.
- Para errores, empezá con un dataset ficticio y una configuración como
  `{"errors":[{"type":"missing","columns":["score"],"rate":0.10}]}`. Se
  admiten `duplicate`, `range`, `missing`, `invalid_category`, `format`,
  `impossible_date`, `inconsistent`, `duplicate_id`, `outlier`, `typo`,
  `encoding`, `incomplete` y `longitudinal`. Podés limitar candidatos con
  `when` o especificar `value`. El registro indica las posiciones desde cero
  y contiene datos antes y después de la modificación.
- REDCap traduce los archivos exportados de un proyecto. Revisá
  `redcap.unsupported` antes de importar el resultado a REDCap. Acepta opciones,
  checkboxes expandidos, rangos numéricos, reglas simples de branching y
  cálculos de la lista documentada. Los nombres de eventos y las repeticiones
  pueden proporcionarse con `--event`, `--instrument` y `--repeat-instance`.

## Interpretación de informes

La distancia KS usa la máxima diferencia entre las CDF empíricas. Wasserstein
se expresa en unidades de la variable (segundos desde el epoch para fechas).
La diferencia estandarizada divide la diferencia de medias por la raíz de la
media de las varianzas. TV es la mitad de la distancia L1 de frecuencias y
Jensen–Shannon es una distancia con logaritmo de base 2. Las asociaciones
incluyen Pearson, Spearman, V de Cramér e información mutua empírica. Para
comparar pares numéricos, las tablas conjuntas usan cortes de cuantil del
original. El informe identifica las primeras 40 columnas comparadas por pares.

`utility: {"target":"campo","task":"classification","holdout":0.25}` activa
TSTR y TRTR usando el mismo conjunto real reservado antes del ajuste. Usá
`task: "regression"` para regresión. Separá participantes o visitas fuera de
la app cuando deban compartir una partición. Los resultados del benchmark
registran las semillas, tiempos, RSS muestreado y memoria CUDA cuando
corresponde. Las prioridades elegidas se incluyen sin ordenar automáticamente
por una puntuación combinada.

Las coincidencias exactas comparan una proyección de los campos evaluados.
DCR y NNDR usan una muestra configurable de filas y una distancia mixta
normalizada por rangos reales. DCR es la distancia al vecino real más próximo.
NNDR divide las distancias al primer y segundo vecino. Seleccioná
`privacy.quasi_identifiers` para medir la presencia de combinaciones raras.
Con `privacy.membership: true`, la generación reserva un conjunto real para
evaluar el AUC de una regla de pertenencia por distancia. Con
`privacy.attribute: {"target":"grupo","features":["edad","score"]}`, mide una
inferencia empírica por vecino más cercano frente a una referencia constante.
Son pruebas específicas de riesgo. Para datos repetidos por persona, prepará la
partición por participante antes de usar indicadores que dependan de independencia.

Los modelos empíricos guardan valores observados de las distribuciones
marginales. Los informes pueden revelar características poco frecuentes y
los scatterplots pueden mostrar observaciones del original. Los modelos,
gráficas y registros de errores requieren el mismo criterio de acceso que
los datos de origen. Las mediciones de privacidad son empíricas. Esta versión
carece de una garantía formal de anonimización o privacidad diferencial.
