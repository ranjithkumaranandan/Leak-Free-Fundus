# Leak-free fundus 
Code for the paper **"Leak-free fundus".

## Files
| File | Purpose |
|---|---|
| `src/leakage_audit.py` | Four-stage rotation-aware duplicate audit (MD5, dHash, geometry-normalised dHash, orientation-aware dHash) and union-find group-wise splitting |
| `src/preprocess.py` | Fundus standardisation: crop to fundus, aspect-preserving padding, 384 px, no CLAHE |
| `src/core.py` | Data loading and augmentation, baseline models (timm), metrics |
| `src/train.py` | Shared training recipe for all models; `--kd` trains the HE-KD student |
| `src/make_teacher.py` | Builds the HE-KD teacher soft labels (mean softmax of 4 trained members) |
| `src/evaluate.py` | Ensemble baseline, result tables with group-bootstrap significance, Grad-CAM attention analysis |
| `data/splits.csv` | **Exact leak-free partitions used in the paper** (Eye Diseases, ODIR-5K patient-wise, jr2ngb external) |
| `data/duplicate_pairs*.csv` | Image pairs linked by the audit |
| `data/teacher_*.csv` | HE-KD teacher soft labels used in the paper |
| `results/T*.csv` | All result tables reported in the paper |

## Datasets (not redistributed)
Eye Diseases Classification: https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification ·
ODIR-5K: https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k ·
jr2ngb: https://www.kaggle.com/datasets/jr2ngb/cataractdataset — place them in one folder and set `CATARACT_RAW` to it.

## Usage
```bash
pip install -r requirements.txt
python src/leakage_audit.py manifest && python src/preprocess.py      # standardise images
# (optional) re-run the audit: leakage_audit.py hash / orient / split  -- data/splits.csv is already provided
python src/train.py --protocol eye_diseases --model densenet121 --seed 42                        # baseline
python src/make_teacher.py --protocol eye_diseases --out data/teacher_eye_diseases.csv \
       --runs densenet121_img224_s42 swin_t_img224_s42 effnetv2_s_21k_img384_s42 mobilenetv3_large_img224_s42
python src/train.py --protocol eye_diseases --model densenet121 --seed 42 --kd data/teacher_eye_diseases.csv --tag KD
python src/evaluate.py report --protocol eye_diseases --proposed densenet121_KD
```
Train the EfficientNetV2-S teacher member with `--img 384`. Seeds used in the paper: 42, 1, 2.

## Licence
MIT
