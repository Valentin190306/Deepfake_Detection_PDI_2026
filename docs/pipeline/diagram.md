# Diagrama del pipeline

```mermaid
flowchart TB
    subgraph S1["1 · Datos"]
        direction TB
        D1["IMD2020 + COCOInpaint"]
        D2[("manifests")]
        D1 --> D2
    end

    subgraph S2["2 · TruFor"]
        direction TB
        M1["preprocess"]
        M2["TruFor congelado"]
        M3["score + mapa + confianza"]
        M1 --> M2 --> M3
    end

    subgraph S3["3 · Cache"]
        direction TB
        C1["normalizar + squash"]
        C2[("cache .npz")]
        C3[("packed .npy")]
        C1 --> C2 --> C3
    end

    subgraph S4["4 · Entrenamiento"]
        direction TB
        T1["merge + split"]
        T2["Swin-T + mapas"]
        T3[("checkpoint")]
        T1 --> T2 --> T3
    end

    subgraph S5["5 · Evaluación"]
        direction TB
        E1["eval.py"]
        E2[("métricas")]
        E1 --> E2
    end

    subgraph S6["6 · Inferencia"]
        direction TB
        I1["imagen"]
        I2["detect / notebook"]
        I3["veredicto + mapa"]
        I1 --> I2 --> I3
    end

    D2 --> M1
    M3 --> C1
    C3 --> T1
    T3 --> E1
    T3 -.-> I1
```

**Leyenda:** rectángulo = paso o proceso; cilindro = artefacto en disco; flecha punteada = ruta opcional (inferencia).
