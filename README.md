# ANN-Based Electrical Fault Detection and Classification on Arduino

A small neural network that classifies the state of a three-phase line from three currents and three voltages, trained in Python and run on an Arduino Uno (simulated in Wokwi).

The project compares the ANN with a Decision Tree and measures accuracy, memory use and execution time on the target microcontroller. **No physical board was used, all embedded results come from the Wokwi simulator.**

## Overview

- **Task:** classify six line states: `No Fault`, `LG`, `LL`, `LLG`, `LLL`, `LLLG`
- **Inputs:** `Ia, Ib, Ic, Va, Vb, Vc` plus one derived feature, `log10(|Ia + Ib + Ic| + 0.001)`
- **Models:** ANN (7-16-8-6, 318 parameters) and Decision Tree (81 nodes, depth 8)
- **Target:** Arduino Uno (ATmega328P, 16 MHz, 32 KB flash, 2 KB RAM, no FPU)
- **Tools:** Python, TensorFlow/Keras, scikit-learn, Google Colab, Arduino IDE, Wokwi

## Workflow

![Project workflow](figures/workflow.png)

*Project workflow from the dataset to the simulated Arduino.*

1. Four binary label columns (`G, C, B, A`) are combined into six classes.
2. The data are split 70/15/15 (train/validation/test, stratified, seed 42). The scaler is fitted on the training set only.
3. The models are trained and evaluated in Python.
4. Weights are exported to `weights.h` (ANN) and the tree is exported to `tree_model.h` as nested `if/else` code.
5. The C code runs on a simulated Arduino Uno and its output is compared with Python.

## Dataset

[Electrical Fault Detection and Classification](https://www.kaggle.com/datasets/esathyaprakash/electrical-fault-detection-and-classification) on Kaggle (file `classData.csv`, 7,861 samples). The data are not included in this repository, please download them from Kaggle and check the licence on the dataset page. The data appear to be simulated, not measured.

| Code (G C B A) | Class | Samples |
|---|---|---|
| 0000 | No Fault | 2,365 |
| 1001 | LG | 1,129 |
| 0110 | LL | 1,004 |
| 1011 | LLG | 1,134 |
| 0111 | LLL | 1,096 |
| 1111 | LLLG | 1,133 |

![Number of samples per class](figures/class_distribution.png)

*Number of samples per class.*

## Key finding

With the six raw measurements, LLL and LLLG faults are almost indistinguishable and all models stay near 85% accuracy. The residual current `|Ia + Ib + Ic|` separates them. Giving the ANN its logarithm as a seventh input raises the test accuracy to 99.75%.

The confusion matrix of the six-input ANN shows the problem: LLL and LLLG are confused with each other. With the seventh input, the confusion almost disappears.

![Confusion matrix, six-input ANN](figures/confusion_matrix_ann_6inputs.png)

*Six-input ANN on the test set (one training run, accuracy 0.856).*

![Confusion matrix, seven-input ANN](figures/confusion_matrix_ann_7inputs.png)

*Final seven-input ANN on the test set (accuracy 0.9975).*

## Results (Python, 1,180 test samples)

| Model | Inputs | Test accuracy | Size |
|---|---|---|---|
| ANN | 6 (raw) | 0.859 | 302 parameters |
| ANN | 10 (four sum features) | 0.865 | 366 parameters |
| ANN | 7 (raw + log feature) | **0.9975** | 318 parameters |
| Decision Tree | 6 (raw) | 0.841 | 219 nodes, depth 10 |
| Decision Tree | 7 (raw + log feature) | 0.986 | 81 nodes, depth 8 |
| Random Forest (300 trees) | 10 (four sum features) | 0.998 | diagnostic only |

The final ANN makes 3 errors on 1,180 test samples (two LLG predicted as LG, one LLL predicted as LLLG).

![Training curves, six-input ANN](figures/training_curves_ann_6inputs.png)

*Training and validation loss and accuracy of the six-input ANN (the same run as the six-input confusion matrix above).*

## Results (Arduino Uno, Wokwi simulation)

| | ANN (7 inputs) | Decision Tree (7 inputs) |
|---|---|---|
| Arduino output equals Python output | 18 / 18 | 18 / 18 |
| Flash (of 32,256 bytes) | 8,696 bytes (26%) | 5,508 bytes (17%) |
| RAM (of 2,048 bytes) | 350 bytes (17%) | 219 bytes (10%) |
| Time per classification (average) | 6,501 µs | to be measured |

Notes:

- The 18 samples (3 per class, from the test set) only check that the C code reproduces the Python model. The accuracy figures above come from the 1,180 Python test samples.
- Flash and RAM figures are for the whole sketch, including `Serial`, `log10`, `exp`, the stored test samples and the printing code. The model weights alone are 1,272 bytes (318 float32 values).
- Timing is measured with `micros()` in the simulator and includes the `log10` feature. It may differ on real hardware.

## Repository structure

Suggested layout, adjust it to your repository:

```
.
├── README.md
├── notebooks/
│   └── ANN_Fault_Detection.ipynb
├── arduino/
│   ├── ann_fault/
│   │   ├── ann_fault.ino
│   │   └── weights.h
│   └── tree_fault/
│       ├── tree_fault.ino
│       └── tree_model.h
├── figures/
│   ├── workflow.png
│   ├── class_distribution.png
│   ├── confusion_matrix_ann_6inputs.png
│   ├── confusion_matrix_ann_7inputs.png
│   └── training_curves_ann_6inputs.png
└── docs/
    └── ANN_Fault_Detection_Report.docx
```

In the Arduino IDE, the folder name and the `.ino` file name must be identical, and the header file must sit in the same folder.

## How to reproduce

**Python (Google Colab)**

1. Download `classData.csv` from Kaggle and upload it to the Colab session.
2. Open `notebooks/ANN_Fault_Detection.ipynb` and run the cells from top to bottom.
3. The export cells generate `weights.h` and `tree_model.h`.

**Arduino**

- *Wokwi:* create an Arduino Uno project, paste the sketch into `sketch.ino` and add the header as a new file with the exact name `weights.h` or `tree_model.h`. The ANN project is at https://wokwi.com/projects/483228116545840129. Press Start and open the Serial Monitor.
- *Arduino IDE:* open the sketch, select **Tools > Board > Arduino Uno** and press **Verify** to see flash and RAM use. No board is needed for this step.

## Limitations

- All embedded results are from simulation, no physical board was tested.
- The data appear to be simulated. Real measurements have noise, harmonics and variable fault resistance, so accuracy would likely be lower.
- Each sample is one instantaneous measurement. A real relay would work on windows of a sampled waveform and would also need fault detection.
- The model uses float32 and is not quantized.
- The Decision Tree depth of the final model was fixed to 8 and not tuned, and the ANN was trained once with a fixed seed.

## Future work

- Run on a physical Arduino with current and voltage sensors (for example ACS712 and ZMPT101B) and an ADC sampling loop.
- Quantize the network to int8.
- Replace `log10` on the board with a threshold comparison on `|Ia + Ib + Ic|`, which is equivalent for the Decision Tree because the logarithm is monotonic.
- Test with noisy, real or waveform-based data.

## License

See the `LICENSE` file in this repository. The dataset has its own licence, see its Kaggle page.
