# Detección de Hemorragia Intracraneal — CNN-BiLSTM v14

Modelo de deep learning para detección multi-clase de hemorragia intracraneal en tomografías (CT), desarrollado como parte de tesis de pregrado en Ingeniería de Sistemas (UNAM, sede Ilo).

## Arquitectura

- **Backbone**: DenseNet121 (pre-entrenado en ImageNet) como extractor de features por slice.
- **Temporal**: Bidirectional LSTM sobre 5 slices consecutivos por estudio, para capturar relación espacial entre cortes.
- **Preprocesamiento**: multi-ventana CT (brain / blood / bone), redimensionado a 224x224.
- **Loss**: Asymmetric Loss (ASL) con gamma por clase, orientada a maximizar recall sin sacrificar F1.
- **Entrenamiento en 2 fases**: Fase 1 (warmup, lr=1e-3) → Fase 2 (fine-tuning, lr decreciente 1e-4 → 2.5e-5).
- **Infraestructura**: Kaggle (T4x2 / P100), TensorFlow con `MirroredStrategy` para multi-GPU.
- **Inferencia**: Test-Time Augmentation (TTA) + búsqueda de umbrales óptimos por clase.

## Clases detectadas

`epidural`, `intraparenchymal`, `intraventricular`, `subarachnoid`, `subdural`, `any` (hemorragia presente, cualquier tipo)

## Resultados (v14, Fase 2 final)

| Métrica | Train | Validación |
|---|---|---|
| AUC | 0.992 | 0.927 |
| Precision | 0.890 | 0.719 |
| Recall | 0.969 | 0.836 |

### Sensibilidad / Especificidad por clase (con TTA + umbrales óptimos)

| Clase | Sensibilidad | Especificidad |
|---|---|---|
| epidural | 0.81 | 0.98 |
| intraparenchymal | 0.80 | 0.85 |
| intraventricular | 0.81 | 0.93 |
| subarachnoid | 0.81 | 0.73 |
| subdural | 0.80 | 0.82 |
| **any (global)** | **0.95** | **0.73** |

El diseño priorizó **alta sensibilidad** (recall) sobre precisión, ya que en un contexto de screening clínico es más costoso un falso negativo (hemorragia no detectada) que un falso positivo.

## Contenido del repositorio

```
notebooks/
  cnn-bilstm-v14-stable.ipynb   # Pipeline completo: carga de datos, arquitectura, entrenamiento, evaluación
results/
  training_curves_v14.png       # Curvas de AUC y Loss (train vs val) por época
  confusion_matrices_v14.png    # Matrices de confusión por clase + sensibilidad/especificidad
metrics/
  history_phase1_v14.json       # Métricas por época — Fase 1
  history_phase2_v14.json       # Métricas por época — Fase 2
  optimal_thresholds_v14.npy    # Umbrales de clasificación óptimos por clase
```

## Nota sobre el modelo entrenado

El archivo de pesos entrenados (`.keras`, ~91 MB) no se versiona en este repositorio por buenas prácticas de control de versiones (repos de Git no deben cargar binarios pesados). El modelo final está disponible bajo pedido o vía el notebook de Kaggle asociado.

## Retos técnicos resueltos durante el desarrollo

- **OOM recurrentes**: causados por mala calibración de batch size + acumulación de `lru_cache` sin límite → resueltos con memory growth flags, `GCCallback` personalizado (limpieza de caché + garbage collection por época) y ajuste de batch por GPU.
- **Pipeline de datos**: carga optimizada de slices desde caché `.npy` sin thread pool, evitando contención por GIL en TensorFlow.
- **Multi-GPU**: entrenamiento distribuido con `MirroredStrategy` sobre T4x2, con métricas y loss sincronizados.
- **Iteración de arquitectura**: pivote desde EfficientNetV2S de vuelta a DenseNet121 por restricciones de hardware, sin sacrificar desempeño.

## Autor

Roger "Leyton" Tarkibukonka — Ingeniería de Sistemas, UNAM (Ilo, Perú)
