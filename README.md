# Mighty Dataset artificial

[**Mighty Linux OS**](https://github.com/Mighty-Linux-OS) · Linux 4 everyone

Genera tablas de prueba relacionadas y datos sintéticos a partir de una tabla. Permite revisar distribuciones, faltantes y asociaciones, e inspeccionar los informes en el equipo local.

## Primeros pasos

La interfaz de línea de comandos requiere Python 3, NumPy, pandas y SciPy. Consultá los comandos y probá con los ejemplos ficticios.

```sh
PYTHONPATH=app/personal python3 -m synthetic --help
```

La vista previa gráfica se abre con `python3 app/personal/gui.py mock --preview`. Revisá el riesgo de revelar información antes de compartir resultados. Las filas generadas a partir de una muestra no representan participantes independientes adicionales.

[Guía científica](app/personal/SYNTHETIC.md) · [Ejemplos](app/personal/scientific-examples/)

## Pruebas

Desde la raíz del proyecto, ejecutá `python3 -m unittest discover -s tests -v`.

## Licencia y responsabilidad

El [código propio](LICENSE) se distribuye bajo la [GPL versión 3 o posterior](COPYING). Las bibliotecas científicas se instalan por separado. Algunos formatos y motores necesitan dependencias opcionales.

Mighty es una distribución personal. La instalación y el uso quedan bajo la exclusiva responsabilidad de quien utiliza el software. Se ofrece sin garantías. En la medida permitida por la legislación aplicable, los autores y colaboradores no responden por daños derivados de su uso. Consultá los apartados 15 a 17 de la licencia.
