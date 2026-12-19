# Casos
Banco INTERNO: entrena con 1 espécimen; NO es la evaluación final. Cada región aparece 2 veces (2 pliegues de entrenamiento distintos); el sufijo #1/#2 indica cuál. Error en pp.

## 1. Regiones donde pagar la foto cara ayudó más (B barata -> B cara)
- Q980_9h_AC_Overview_Vilella#1: 5,5 -> 1,5 pp
- Q980_9h_AC_Overview_Vilella#2: 24,6 -> 20,9 pp
- Q980_0h_WC_Overview_Nital#2: 24,6 -> 21,6 pp

## 2. Regiones donde la foto cara EMPEORÓ
- AsCast_Overview_Vilella#1: 6,2 -> 10,5 pp
- AsCast_Overview_Nital#2: 8,1 -> 11,1 pp
- AsCast_Overview_Nital#1: 14,5 -> 16,2 pp

## 3. Errores «con confianza» de B vista baja (riesgo por debajo de la mediana y error grande)
- AsCast_Detail_Nital#1: riesgo 0,28, error 36,2 pp
- Q980_0h_WC_Overview_Nital#2: riesgo 0,37, error 24,6 pp
- AsCast_Detail_Vilella#1: riesgo 0,30, error 18,8 pp

## 4. Lo que aceptan los métodos que se abstienen (A y E)
Aquí el riesgo más bajo NO significa menos error: aceptan justo las medidas en las que se equivocan más.

### A · umbral de Otsu + riesgo — cobertura 8 %, error sobre sus medidas aceptadas 51,1 pp
- AsCast_Detail_Nital#2: riesgo 0,01, error 51,1 pp, vistas bse_low
- AsCast_Detail_Nital#1: riesgo 0,01, error 51,1 pp, vistas bse_low

### E · mezcla de vistas con puerta — cobertura 17 %, error sobre sus medidas aceptadas 25,1 pp
- AsCast_Detail_Nital#1: riesgo 0,01, error 45,3 pp, vistas bse_low
- AsCast_Detail_Nital#2: riesgo 0,01, error 40,3 pp, vistas bse_low
- Q980_9h_AC_Overview_Nital#1: riesgo 0,03, error 4,9 pp, vistas bse_low;bse_high
- AsCast_Overview_Nital#1: riesgo 0,03, error 9,7 pp, vistas bse_low;bse_high
