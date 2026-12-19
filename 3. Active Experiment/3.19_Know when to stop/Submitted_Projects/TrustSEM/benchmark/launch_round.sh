#!/usr/bin/env bash
# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
# Test round with the big prompt (BIG-PROMPT.md). Usage: benchmark/launch_round.sh <nombre>   (gpt|deepseek|mimo|nvidia|gemini|sonnet|fable)
cd "$(dirname "$0")/.." || exit 1
V=()
case "$1" in
  gpt)      M=openai/gpt-6-astra; V=(--variant medium); A="Dudar: señal de aceptación tras pagar la vista cara (desacuerdo barata-cara; declara el coste). Medir: normalización afín por imagen centrada en la moda del histograma, sin rango" ;;
  deepseek) M=deepseek/deepseek-v4-pro; A="Dudar: estabilidad de la medida al perturbar levemente la imagen. Medir: limpiar el ruido antes (mediana o bilateral) sin borrar carburos pequeños" ;;
  mimo)     M=xiaomi-token-plan-sgp/mimo-v2.6-pro; A="Dudar: bordes entre fases de lo predicho. Medir: rango calculado con las imágenes de entrenamiento y congelado (no por imagen de prueba)" ;;
  nvidia)   M=nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b; A="Dudar: forma y tamaño de las manchas predichas (no sus bordes). Medir: añadir a los rasgos de rango otros sin rango" ;;
  gemini)   M=google/gemini-4-hydrogen; A="Dudar: antes que nada describe si el error o el riesgo siguen al ataque (Nital, Vilella) o al aumento; es la línea base a superar. Medir: añadir a cada píxel rasgos globales del histograma de su imagen" ;;
  sonnet)   M=anthropic/claude-sonnet-5-5; V=(--variant medium); A="Dudar: antes que nada describe si el error o el riesgo siguen al ataque (Nital, Vilella) o al aumento; es la línea base a superar. Medir: añadir a cada píxel rasgos globales del histograma de su imagen" ;;
  fable)    M=anthropic/claude-fable-5-2; V=(--variant medium); A="Dudar: antes que nada describe si el error o el riesgo siguen al ataque (Nital, Vilella) o al aumento; es la línea base a superar. Medir: añadir a cada píxel rasgos globales del histograma de su imagen" ;;
  *) echo "uso: $0 gpt|deepseek|mimo|nvidia|gemini"; exit 1 ;;
esac
mkdir -p "borradores/r3_$1"
echo "=== $1 · $M · $(date +%H:%M:%S) ==="
timeout 3600 ~/.local/bin/opencode run -m "$M" "${V[@]}" "Tu nombre es $1 y tu ángulo es: $A. Sigue los archivos adjuntos." \
  -f benchmark/CHALLENGE-3.19.md -f benchmark/BIG-PROMPT.md -f benchmark/TEST-ROUND.md 2>&1 | tee "borradores/r3_$1/salida.log"
echo "=== fin $1 · $(date +%H:%M:%S) ==="
