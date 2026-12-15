# ⚽ Football Player & Referee Detection and Tracking

Detects and tracks football players, goalkeepers and referees in match footage with **YOLO11** and **ByteTrack**.

![Validation predictions](results/val_predictions.jpg)

## Results

YOLO11s trained for 100 epochs on a Tesla T4 (about 20 minutes, best weights at epoch 80). Measured on the 120-image validation split:

| Class | Precision | Recall | AP50 | AP50-95 |
|---|---|---|---|---|
| **All** | **0.881** | **0.863** | **0.872** | **0.464** |
| Player | 0.890 | 0.879 | 0.882 | 0.546 |
| Referee | 0.881 | 0.843 | 0.871 | 0.403 |
| GoalKeeper | 0.870 | 0.867 | 0.863 | 0.443 |

- **The model rarely confuses the classes.** In the normalized confusion matrix, 98% of players, 96% of referees and 92% of goalkeepers get the right label, although players make up 91% of the boxes.
- **Most false positives are extra "Player" boxes**, probably on people who are not labeled, such as substitutes and staff near the touchline.
- **mAP50-95 (0.46) is much lower than mAP50 (0.87).** The players are small in wide broadcast shots, so the model finds them but its boxes are not always tight.
- The validation loss stops improving after about epoch 50 while the training loss keeps falling, so more training would not help much; more data would.

| Training curves | Confusion matrix |
|---|---|
| ![Training curves](results/training_curves.png) | ![Confusion matrix](results/confusion_matrix_normalized.png) |

## Dataset

Exported from Roboflow in YOLO format: **600 frames** from broadcast footage with **9,939 bounding boxes**, split 80/20 with a fixed seed (the export had no validation split).

| Split | Images | Player | Referee | GoalKeeper | Boxes |
|---|---|---|---|---|---|
| Train | 480 | 7,316 | 433 | 269 | 8,018 |
| Valid | 120 | 1,757 | 102 | 62 | 1,921 |
| **Total** | **600** | **9,073** | **535** | **331** | **9,939** |

Every label file is checked before training: 5 values per line, a valid class ID, numbers only, and box coordinates inside `[0, 1]`. All 600 files passed.

The frames are randomly split, so the validation set can contain frames from the same matches as the training set. Scores on footage from unseen matches would likely be lower.

## Pipeline

```text
Roboflow zip (Google Drive)
   → unzip to local Colab disk
   → label validation + class counts
   → 80/20 train/validation split
   → YOLO11s training (100 epochs, 640×640, early stopping patience 20)
   → per-class evaluation (precision, recall, AP50, AP50-95)
   → ByteTrack tracking on a match video
```

Tracking settings: `bytetrack.yaml`, confidence 0.25, IoU 0.5, persistent IDs, processed frame by frame so long videos fit in memory.

## How to run

1. Put the Roboflow export (YOLOv8/YOLOv11 format zip) in `MyDrive/Player Detection/` on Google Drive.
2. Optional: put a match video in `MyDrive/Player Detection/videos/` for the tracking step.
3. Open `Player_Detection.ipynb` in Google Colab, choose a T4 GPU and run all cells.

The notebook saves weights, plots and a `metrics_val.json` file back to Drive, and its last cell prints a summary of the run.

## Files

| File | Description |
|---|---|
| `Player_Detection.ipynb` | Full pipeline with outputs: data checks, training, evaluation, tracking |
| `results/` | Training curves, confusion matrix, PR curve and validation predictions |
| `Screenshot (201–204).png` | Frames from an earlier tracking run on a match video |

## Next steps

- Test on frames from matches that are not in the training data
- Assign players to teams from jersey colours
- Measure distance covered per tracked player

## Tech

Python · Ultralytics YOLO11 · ByteTrack · PyTorch · OpenCV · Google Colab
