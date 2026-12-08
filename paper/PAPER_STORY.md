# La foto torcida

## Una historia sobre modelos, preguntas y andamios

Imagina que te enseñan una fotografía girada y te preguntan: «¿Cuántos grados hay que rotarla para dejarla derecha?»

Puedes tardar un segundo. Reconoces una silla, una persona o el horizonte, y sabes qué dirección debería tener. Para una persona es una tarea casi automática. Para un modelo multimodal grande, no lo es tanto.

Ese es el punto de partida de **RotBench**, un benchmark de 350 imágenes que evalúa si los modelos pueden identificar rotaciones de 0°, 90°, 180° y 270°. El resultado es incómodo: los modelos reconocen bien muchas imágenes derechas, pero confunden con facilidad las rotaciones laterales, sobre todo 90° y 270°.

Nuestro trabajo empieza con una pregunta distinta:

> ¿Cuánto cambia el resultado si, en lugar de pedirle al modelo que calcule el ángulo, le enseñamos las cuatro posibles correcciones y le preguntamos cuál está derecha?

No cambiamos el modelo. Cambiamos la forma de preguntarle.

## El truco de las cuatro fotografías

Supón que, en vez de darte una sola foto torcida, te damos cuatro tarjetas:

- una sin girar;
- otra girada 90°;
- otra girada 180°;
- otra girada 270°.

Solo tienes que señalar la que está derecha.

Eso es un **correction grid**: las cuatro correcciones candidatas aparecen en una sola imagen compuesta. Si eliges la tarjeta que necesitaba una corrección de 270°, recuperamos el ángulo original con una resta. La pregunta ya no es «¿qué ángulo ves?», sino «¿cuál de estas opciones está derecha?».

Es un **andamio visual**: una ayuda que se usa durante la inferencia, mientras el modelo responde. No modifica sus pesos, no lo entrena y no le enseña nada nuevo. Le damos una estructura que facilita la decisión.

La idea no nace de cero. El paper original de RotBench ya exploró dos andamios relacionados:

- **Rotation Grid** presenta la imagen junto a copias giradas y pide razonamiento angular, con una variante guiada que usa una imagen ancla.
- **Normalized Rotation Voting** gira la entrada varias veces, normaliza algebraicamente las predicciones y vota. Ya señalaba sus costes: cuatro llamadas y una suposición de ángulos discretos.

Nuestro método es una variante: presentamos correcciones candidatas y pedimos el panel derecho. Nuestra agregación, además, mantiene fija la imagen y cambia los mappings entre letras y ángulos. No reclamamos haber inventado los grids ni la votación.

## El salto

Los resultados son grandes. En RotBench-small, con 50 imágenes, cuatro rotaciones y tres repeticiones —600 consultas por condición—:

| Modelo | Directo | Correction grid |
|---|---:|---:|
| Clef-27B, 1x | 48.5% | 90.7% |
| gemma4:31b, 1x | 49.5% | 86.8% |
| qwen2.5vl:7b, 1x | 30.5% | 55.2% |

En RotBench-large, con 300 imágenes y 3.600 consultas por condición, Clef pasa de **59.3% a 97.6%**.

La comparación es dentro del mismo modelo. No estamos comparando un modelo fuerte con andamio contra otro débil sin él. Y como las rotaciones de una misma imagen no son independientes, calculamos la incertidumbre remuestreando imágenes, no consultas sueltas. Los intervalos emparejados del 95% excluyen cero en todas las comparaciones directas.

Pero aquí aparece la primera advertencia: **esto no significa que el modelo haya aprendido a percibir mejor la rotación**.

El protocolo directo mide una cosa: identificar la rotación sin ese apoyo visual. El grid mide otra: resolver la tarea con un andamio. Son preguntas distintas. Nuestro resultado es compatible con la conclusión de RotBench: sin apoyo, los modelos siguen fallando.

## El detalle incómodo: Qwen tiene una letra favorita

Al cambiar la pregunta, aparece un problema nuevo. Si las opciones se llaman A, B, C y D, el modelo puede preferir una letra por razones que no tienen nada que ver con la imagen.

Qwen2.5-VL-7B elige **D en el 67.0%** de las respuestas con grid a resolución nativa. Clef y gemma no muestran esa preferencia concreta. Por tanto, no es una ley universal de los grids; es una conducta específica del modelo.

Esto importa porque una accuracy alta puede esconder dos cosas a la vez: que el modelo entiende algo de la tarea y que además tiene un sesgo de opción. Si solo miramos el porcentaje de aciertos, no vemos la segunda.

## Votar cuatro veces

Una forma de reducir la dependencia de una sola disposición de letras es repetir la consulta con cuatro mappings distintos. Después convertimos cada letra elegida en su ángulo de corrección y votamos.

Con qwen, la agregación llega a **66.5%**, frente al 54.0% de una consulta individual tomada de esas mismas permutaciones: **+12.5 puntos**, con cuatro veces el coste de consulta.

Pero hay dos matices:

1. Las respuestas individuales siguen eligiendo D el 68.5% de las veces. Votar no elimina la preferencia; la compensa parcialmente al cambiar las posiciones.
2. Cuando las cuatro respuestas coinciden, el resultado es espectacular: 94 aciertos de 95 filas. Pero eso solo ocurre en el 15.8% de los casos. Es una señal descriptiva interesante, no una política de abstención validada.

## Descartando explicaciones fáciles

Quizá el grid funciona porque la imagen se ve mejor o porque cambia la forma del lienzo. Probamos ambas cosas.

- Duplicar la resolución cambia poco: qwen pierde 2.8 puntos y Clef gana 0.8.
- Pasar de una cuadrícula 2x2 a una fila 1x4 cambia +1.5 puntos para Clef.

Estos intervalos no demuestran equivalencia exacta. Pero los grandes saltos direct→grid sobreviven a ambos cambios, así que layout y resolución no son una explicación suficiente.

Tampoco sabemos qué parte del andamio produce la mejora: cambian la entrada visual, el prompt y el espacio de respuesta a la vez. Y aunque el diseño se inspira en el buen reconocimiento de imágenes derechas, qwen solo acierta el 22% de los 0° en el protocolo directo. Ese mecanismo, por sí solo, no basta.

## Lo que hemos aprendido

La conclusión no es «los modelos ya entienden la rotación». Tampoco es «el protocolo directo era una mala pregunta y el grid es la buena».

La conclusión es más útil y más modesta:

> El rendimiento medido depende mucho de la estructura visual que damos al modelo. Un andamio puede mejorar mucho la resolución de la tarea sin cambiar el modelo, pero introduce sus propios sesgos y costes.

Por eso conviene informar juntos del protocolo directo y del protocolo con andamio, de las distribuciones de opciones, de la incertidumbre por imagen y del coste de inferencia. Ninguno cuenta toda la historia por separado.

## La moraleja

Volvamos a la fotografía torcida.

Si alguien falla al calcular el ángulo, puede que no sepa orientarse. Pero si acierta cuando le enseñas las cuatro opciones ya giradas, has aprendido algo distinto: **puede resolver la tarea cuando le das la estructura adecuada**.

Eso no lo convierte en un experto en rotación. Tampoco hace inútil el resultado. Nos dice qué puede elicitarse del modelo, qué sesgos aparecen al hacerlo y cuánto cuesta.

No hemos curado al modelo. Hemos aprendido a preguntarle de otra manera y, sobre todo, a medir con honestidad qué significa su respuesta.

## Para comprobarlo

- Manuscrito firmado: [`main_final.pdf`](main_final.pdf)
- Resumen numérico: [`../results/paper_summary.json`](../results/paper_summary.json)
- Pipeline completo: [`../experiments/run_paper.sh`](../experiments/run_paper.sh)
- Tests y construcción: `make verify` desde la raíz del repositorio
