# Pacote de inferência — patologias em pavimento (v1.0.0)

Detecção (bbox) + classificação de patologias em imagens de pavimento rígido.

- **Detector** `yolo26n` (1 classe `patologia`): encontra os defeitos.
- **Classificador** `yolo26n-cls` (3 classes): `panela`, `remendo`, `otherwise`.
- **Pós-processo**: remove caixas aninhadas e recorta 1,5× para o classificador.

## Estrutura

```
patologia_v1/
├── weights/                 # pesos .pt e .onnx
├── patologia/               # pacote Python (pipeline + CLI)
│   ├── pipeline.py
│   └── cli.py
├── docs/
│   ├── patologia.md         # o que é cada patologia e critérios
│   ├── modelo.md            # arquitetura, dados, métricas, limitações
│   └── inferencia.md        # passo a passo, parâmetros, saídas
├── examples/                # imagem de exemplo + saída esperada
├── requirements.txt
└── metadata.json
```

## Instalação

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Requer `ultralytics`, `opencv-python`, `numpy` e `torch`. GPU opcional (CPU funciona).

## Uso rápido

```bash
python -m patologia.cli --source examples/exemplo.png --out saidas/exemplo --device 0
```

Saída: `saidas/exemplo/annotated/*.png`, `deteccoes.csv`, `resumo.json`.

```python
import cv2
from patologia import PatologiaPipeline

pipe = PatologiaPipeline(device="0")          # conf=0.40 por padrão
img = cv2.imread("examples/exemplo.png")
dets = pipe.predict(img)
for d in dets:
    print(d.label, round(d.cls_conf, 3), tuple(round(v) for v in d.box))
cv2.imwrite("anotado.png", pipe.annotate(img, dets))
```

## Desempenho (val fixo de 124 imagens / 210 objetos)

| etapa | métrica |
|---|---|
| detecção | mAP50 0,889 · mAP50-95 0,668 |
| detecção | F1 0,838 @conf 0,40 · 0,844 @0,50 |
| classificação (crop) | top1 0,839 |
| pipeline (tipo nos TP) | 91,4% (remendo 94,4% · panela 50%) |

Custo: 2,53 M params, ~1,2 ms/imagem (detector, RTX 6000 Ada) + ~0,1 ms/objeto.

## Limitações principais

1. Patologias **< 0,1% da imagem** (≲65 px): recall ~31%.
2. **Panela × remendo** é ambíguo no rótulo; metade das panelas é classificada como remendo.
3. O classificador **não** filtra falso positivo do detector (só ~6% dos FP caem em `otherwise`).
4. Use no mesmo domínio das imagens de treino (varredura de pavimento rígido, 2048²).

Detalhes em `docs/`.
