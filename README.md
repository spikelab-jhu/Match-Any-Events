# Match-Any-Events: Zero-Shot Motion-Robust Feature Matching Across Wide Baselines for Event Cameras

**Official implementation for the paper: [Match-Any-Events: Zero-Shot Motion-Robust Feature Matching Across Wide Baselines for Event Cameras](https://arxiv.org/pdf/2604.18744)**

<img width="2007" height="782" alt="teaser" src="https://github.com/user-attachments/assets/2402f354-def2-4f4a-bedc-164448bd34c3" />

## TODO (Updated 12/15)
- [x] ~~Realtime Demo~~
- [x] ~~Evaluation Script~~
- [x] ~~Pretrained Weights (Event matching | Cross-modality matching)~~
- [ ] Data generation pipeline (E-MegaDepth format and motion script released)
- [x] ~~Training Script~~
- [ ] SETS Module Script

## Update (12/15)
- New event-event weights `event_matching_v2_1.pth` and image-event (cross-modality) weights `image_event_matching_v2.pth`.
- Training script and the E-MegaDepth data format.
- Download links for the new weights and the ECM benchmark (see [Pretrained Weights](#pretrained-weights-on-e-megadepth) and [Dataset (ECM)](#dataset-ecm)).
- Architecture and training changes:
  - Fixed a positional embedding issue, improving the performance on high-resolution data.
  - Fixed a bug in patch center alignment.
  - The DPT head's resampling and the subpixel 3x3 window keep each feature on its pixel.
  - Training: now uses bf16 mixed precision and scene-balanced sampling like Efficient-LoFTR, reducing the original training time by 2/3.

## Performance
Relative pose AUC@5 / @10 / @20 (%) of the released weights, from `evaluate.py` with the commands in [Evaluation](#evaluation).

| Matching | Weights | ECM | M3ED | EDS |
|---|---|---|---|---|
| event-event | `event_matching_v2_1.pth` | 58.7 / 75.4 / 85.3 | 56.1 / 70.3 / 80.0 | 46.5 / 60.2 / 71.2 |
| image-event | `image_event_matching_v2.pth` | 57.7 / 74.5 / 84.9 | 57.3 / 70.1 / 78.6 | - |

- Pose error: the maximum of the rotation and translation errors (EDS: rotation only), over 5 RANSAC runs per pair.

## Requirements

Code was tested with the following environment setup. 

* **System:** Ubuntu 20.04 / 22.04
* **Python:** 3.10
* **CUDA:** 12.9

Install requirements as in the requirements.txt file.

```bash
pip install -r requirements.txt
```
### Pretrained Weights on E-MegaDepth
| Weights | Matching | Used by | Download |
|---|---|---|---|
| `event_matching_v2_1.pth` | event-event | demo and evaluation (default) | [here](https://livejohnshopkins-my.sharepoint.com/:u:/g/personal/rzhan158_jh_edu/IQAMVDaREeCuR7F1v0teIHZkAfYVxmbiNVH989hit9Lmr7c) |
| `image_event_matching_v2.pth` | image-event | evaluation with `--test_hetero True` | [here](https://livejohnshopkins-my.sharepoint.com/:u:/g/personal/rzhan158_jh_edu/IQDDEDWJ-FrFTbvaG6hSz8IEAbVBTTIpJ5jsm4DhlhMeVuM) |
| `dinov3_vits16_pretrain_lvd1689m-08c60483.pth` | DINOv3 ViT-S/16 | training only | [DINOv3](https://github.com/facebookresearch/dinov3) |

Create a folder named `pretrained` and move the pretrained weights into this folder so that loading is supported directly in the demo and evaluation scripts. From the command line (`?download=1` downloads the file):

```bash
mkdir -p pretrained
wget -O pretrained/event_matching_v2_1.pth "https://livejohnshopkins-my.sharepoint.com/:u:/g/personal/rzhan158_jh_edu/IQAMVDaREeCuR7F1v0teIHZkAfYVxmbiNVH989hit9Lmr7c?download=1"
wget -O pretrained/image_event_matching_v2.pth "https://livejohnshopkins-my.sharepoint.com/:u:/g/personal/rzhan158_jh_edu/IQDDEDWJ-FrFTbvaG6hSz8IEAbVBTTIpJ5jsm4DhlhMeVuM?download=1"
```

```text
Match-Any-Events/
├── data/
│   ├── ECM/
│   └── E-MegaDepth/
└── pretrained/
    ├── event_matching_v2_1.pth
    ├── image_event_matching_v2.pth
    └── dinov3_vits16_pretrain_lvd1689m-08c60483.pth
```

### Dataset (ECM)

Download `ECM.zip` (15.7 GB) [here](https://livejohnshopkins-my.sharepoint.com/:u:/g/personal/rzhan158_jh_edu/IQDTQGe5o6dFTKe7g1cJew_QARlhgJGXZhnUZYQsv-sKhbk) and unzip it into `data/`. Then pass `--ecm_dir ./data/ECM` to the evaluation.

```bash
mkdir -p data
wget -O data/ECM.zip "https://livejohnshopkins-my.sharepoint.com/:u:/g/personal/rzhan158_jh_edu/IQDTQGe5o6dFTKe7g1cJew_QARlhgJGXZhnUZYQsv-sKhbk?download=1"
unzip data/ECM.zip -d data    # creates data/ECM
```

- The evaluation by default uses the first 128 ms of events of each frame (`interval_ms`).

### Dataset (E-MegaDepth)
E-MegaDepth simulates events on [MegaDepth](https://www.cs.cornell.edu/projects/megadepth/), using the image pairs and indices of [LoFTR](https://github.com/zju3dv/LoFTR).

The motion behind each event voxel is made as follows:
1. Each MegaDepth image is center-cropped to 16:9 and converted to grey.
2. `generate_transformed_images` in `dataset/e_megadepth/random_motion.py` warps the image along a random in-plane motion: a rotation up to pi/48 and a shift up to 2.5% of the image size, starting from the unwarped image.
3. The warped frames are rendered at 360x640 and 530 fps over 0.3 s. `write_timestamp` writes their timestamps.
4. The frames are converted to events with an event simulator ([ESIM](https://github.com/uzh-rpg/rpg_esim)).
5. The events are binned into a voxel grid with `Adaptive_interval` (`representations/`).

```text
<mega_dir>/
├── e_mega/
│   └── <scene_id>/images/<image_name>.h5     # one file per MegaDepth image
└── train-data/megadepth_indices/            # LoFTR's MegaDepth indices
    ├── scene_info_0.1_0.7/                  # training pairs (validation: test_list_short.txt)
    ├── scene_info_val_1500/                 # MegaDepth-1500 test pairs
    └── trainvaltest_list/                   # train_list.txt, test_list_short.txt, val_list.txt
```

## Realtime Demo
https://github.com/user-attachments/assets/499cae1e-2d56-4894-91d4-0e6ed692b2d2

* **System:** Ubuntu 22.04
* **Cameras:** 2 x Prophesee Gen3 VGA (640x480)
* **SDK:** Metavision SDK 4.6 [https://docs.prophesee.ai/stable/installation/index.html](https://docs.prophesee.ai/stable/installation/index.html)

Run the demo script using the serial numbers of your cameras. If you are using Prophesee cameras, they are 8-digit numbers that can be found in Metavision Studio.

```bash
python realtime_demo.py --s1 YOUR_SERIAL_NUMBER1 --s2 YOUR_SERIAL_NUMBER2
```
## Training
Training uses E-MegaDepth (`--mega_dir`, see Dataset) and starts the ViTs from the DINOv3 weights in `pretrained/`. `--lr` is the learning rate at batch size 64; it and the warm-up are scaled by the batch size.

Event-event matching (`event_matching_v2_1.pth`):
```bash
python train_lightning.py --exp event-event --lr 9.6e-4 --batch_size 36 --train_event True --train_mega True --num_workers 16 --mega_dir <mega_dir>
```

Image-event matching:
```bash
python train_lightning.py --exp image-event --image_event --lr 9.6e-4 --batch_size 36 --train_mega True --num_workers 16 --mega_dir <mega_dir>
```

- Logs and checkpoints are saved to `.log/<date>/<exp>`.
- `--resume <path>/checkpoints/last.ckpt` continues a run.
- `--ckpt_path <weights>` starts from trained weights. With `--image_event` and event-event weights, the image ViT starts from DINOv3.

## Evaluation
`evaluate.py` loads `./pretrained/event_matching_v2_1.pth` by default. `--ckpt_path` takes other weights, or a training checkpoint (`.ckpt`).

```bash
# ECM (downloaded to ./data/ECM)
python evaluate.py --test_set ecm --repre event_stack --ecm_dir ./data/ECM
# M3ED (<m3ed_dir>: the test sequences)
python evaluate.py --test_set m3ed --repre event_stack --m3ed_dir <m3ed_dir>
# EDS (<eds_dir>: the 8 sequences of dataset/MAE/eds_indices.json, 10261 pairs; --eds_pairs teaser: 100 pairs of 11_all_characters)
python evaluate.py --test_set eds --repre event_stack --eds_dir <eds_dir>
# E-MegaDepth, MegaDepth-1500 pairs
python evaluate.py --test_set emega --mega_dir <mega_dir>
```

For image-event matching, add the image-event weights and `--test_hetero True`:
```bash
python evaluate.py --test_set ecm --repre event_stack --ecm_dir ./data/ECM --ckpt_path ./pretrained/image_event_matching_v2.pth --test_hetero True
```

- The script prints the pose AUC@5/10/20 and the matching precision.
- Pose errors are the maximum of the rotation and translation errors (EDS: rotation only).
- `--vis` shows the matches of each pair.

## Citation
```bibtex
@inproceedings{zhang2026match,
  title={Match-any-events: Zero-shot motion-robust feature matching across wide baselines for event cameras},
  author={Zhang, Ruijun and Su, Hang and Daniilidis, Kostas and Wang, Ziyun},
  booktitle={European Conference on Computer Vision},
  pages={317--337},
  year={2026},
  organization={Springer}
}
```

## Acknowledgements

This project is built upon the foundational code provided by [ELoFTR: https://github.com/zju3dv/efficientloftr](https://github.com/zju3dv/efficientloftr). We thank the authors for releasing their code.

We would like to thank the authors for their open-source implementations, which inspired parts of this project:
* [ESim: https://github.com/uzh-rpg/rpg_esim](https://github.com/uzh-rpg/rpg_esim)
* [A-ViT: https://github.com/NVlabs/A-ViT](https://github.com/NVlabs/A-ViT)

## License
This project is released under the [MIT License](LICENSE).
