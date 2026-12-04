# Mandibular Ridge AI

Open-source deep learning pipeline for classifying edentulous mandibular ridges on panoramic radiographs.

> **Status: early development.** There is no trained model or stable release yet. Code is being moved here from the research workspace, piece by piece.

## Why

The shape of the residual mandibular ridge guides complete-denture and implant planning. Today it is classified by eye, and results vary between clinicians. Panoramic radiographs are the cheapest and most widely available imaging in public dental services, so an open, reproducible classifier could support treatment planning where CBCT and commercial AI tools are not available.

## Approach

- Detection and classification with [YOLOv7](https://github.com/WongKinYiu/yolov7) (GPL-3.0).
- Classification scheme and classes: to be documented.
- Multicenter dataset from FOP/UNICAMP and UFSC. Images are **not** distributed (see [`data/README.md`](data/README.md)).

## Repository layout

```
configs/        dataset config for YOLOv7
data/           local data only, ignored by git (see data/README.md)
src/ridgeai/    Python package
tests/          automated tests
```

## Getting started

```bash
git clone https://github.com/joaovcunhac/mandibular-ridge-ai.git
cd mandibular-ridge-ai
pip install -e .

# YOLOv7 is used as an external dependency
git clone https://github.com/WongKinYiu/yolov7.git third_party/yolov7
```

### Patient-level data split

Every radiograph from the same patient goes to the same split, so the model is never tested on a patient it saw during training. Classes are kept balanced across splits.

```bash
ridgeai-split --manifest data/manifest.csv --out data/splits --seed 42
```

This writes `train.txt`, `val.txt` and `test.txt` (lists of image paths read by YOLOv7) and `split_manifest.csv` (each image with its assigned split).

## Roadmap

- [x] Patient-level, class-stratified train/val/test split
- [ ] Dataset preparation: anonymization check and YOLO label export
- [ ] Training with YOLOv7
- [ ] Evaluation: per-class precision and recall, confusion matrix, agreement with human examiners
- [ ] Inference on a folder of radiographs
- [ ] Simple interface for clinicians with no programming background
- [ ] Documentation in English and Portuguese

## Data and ethics

This repository contains no patient images or identifiable data. Trained weights will only be released if the research ethics committee allows it.

## Team

- João Victor Cunha Cordeiro, DDS, MSc, PhD candidate, Piracicaba Dental School (FOP/UNICAMP)
- Supervisor: Prof. Dr. Marcelo Ferraz Mesquita (FOP/UNICAMP)
- In collaboration with the Federal University of Santa Catarina (UFSC), the University of São Paulo (USP) and the University of Pittsburgh

## License

GPL-3.0, because the project builds on YOLOv7, which is GPL-3.0. See [`LICENSE`](LICENSE).

## Citation

If you use this code, please cite it with the metadata in [`CITATION.cff`](CITATION.cff).

---

### Resumo em português

Pipeline de código aberto para classificar rebordos mandibulares edêntulos em radiografias panorâmicas com inteligência artificial (YOLOv7). Projeto de doutorado na FOP/UNICAMP, em fase inicial. As imagens de pacientes não são distribuídas.
