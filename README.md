# GoPro 이미지 복원 CNN

흐린 RGB 이미지에서 보정값을 예측해 입력에 더하는 Residual U-Net입니다.
잔차 블록의 합성곱을 두 가지 방식으로 학습할 수 있습니다.

| 옵션 | 잔차 블록 |
| --- | --- |
| `square` (기본값) | 3×3 합성곱 → ReLU → 3×3 합성곱 |
| `rectangular` | 1×5 가로 합성곱 → ReLU → 5×1 세로 합성곱 |

두 블록 모두 패딩으로 해상도를 유지하고 입력 특징을 출력에 더합니다.
직사각형 블록의 합성곱 가중치 수는 채널 수가 같을 때 블록당 18C²에서 10C²로 줄어듭니다. 여기서 C는 블록 내부의 채널 수입니다.
직사각형 모델은 새로 학습해야 합니다. 구조 선택 정보가 없는 기존 `best.pt`는 기본 정사각형 모델로 로드합니다.

## 사용법

Python 3.10 이상에서 아래 명령을 실행합니다. `GOPRO_Large.zip`은 [GoPro 데이터 페이지](https://seungjunnah.github.io/Datasets/gopro)에서 받습니다.
원래 실험과 같은 영상 단위 학습·검증 분할이 `split.json`에 들어 있습니다.

```bash
python -m pip install -r requirements.txt
python train.py --data GOPRO_Large.zip --output runs/rectangular --block-kernel rectangular
python infer.py --input blurred_images --output results --weights runs/rectangular/best.pt
```

기본 학습 설정은 `config.json`에서 조정할 수 있습니다. 학습은 검증 PSNR이 가장 높은 가중치를 `best.pt`에 저장합니다.
추론은 기본으로 4방향 TTA를 사용하고 입력과 같은 해상도의 PNG를 저장합니다.
입력 폴더 경로를 넘기기 전에 ZIP으로 받은 블러 이미지를 압축 해제합니다.

## 같은 검증 세트에서 비교

```bash
python train.py --data GOPRO_Large.zip --output runs/square --block-kernel square
python train.py --data GOPRO_Large.zip --output runs/eval-square --weights runs/square/best.pt --tta
python train.py --data GOPRO_Large.zip --output runs/eval-rectangular --weights runs/rectangular/best.pt --tta
```

두 평가의 `full_validation.csv`에서 이미지별 PSNR을 비교할 수 있습니다.
