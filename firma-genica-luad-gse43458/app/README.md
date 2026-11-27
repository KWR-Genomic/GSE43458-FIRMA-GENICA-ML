# Prototipo demostrativo (Streamlit)

Esta carpeta contendrá el código del prototipo descrito en la sección 8.7 del documento: una aplicación
web en Streamlit que recibe los valores de expresión de los cinco genes de la firma Forward
(SOSTDC1, SPP1, WIF1, SCGB1A1 y FABP4) y devuelve la puntuación de un clasificador Random Forest.

El prototipo es demostrativo y no constituye una herramienta diagnóstica. El modelo final evaluado en el
documento se guarda en `resultados/modelado/modelo_final_forward_rf.joblib` (cuaderno 02) y puede
cargarse con `joblib.load`.
