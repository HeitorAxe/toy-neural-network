# Toy Neural Network

A simple "from scratch" implementation of a Neural Network to classify handwritten digits from the MNIST dataset.

## Setup

1. **Install Dependencies:**
Make sure you have a `requirements.txt` file with:
```text
numpy>=1.20.0
matplotlib>=3.4.0
Pillow>=9.0.0

```


Then run:
```bash
pip install -r requirements.txt

```


2. **Dataset:**
Ensure your MNIST dataset files are located in the `./input` directory with the following structure:
* `input/train-images-idx3-ubyte/train-images-idx3-ubyte`
* `input/train-labels-idx1-ubyte/train-labels-idx1-ubyte`
* ...etc.



## Usage

You can run the script using the following command-line arguments:

### Training

* **Stochastic Training:**
`python main.py --mode train --method stochastic`
* **Batch Training:**
`python main.py --mode train --method batch`

### Evaluation & Visualization

* **Show Confusion Matrix Graph:**
`python main.py --mode train --show_graph`
* **Test with Drawing Canvas:**
`python main.py --mode train --show_canvas`
![canvas examples image](images/canvas.png)

## Project Structure

* `main.py`: Entry point and CLI logic.
* `neural_network.py`: The core NN architecture and training logic.
* `mnist_dataloader.py`: Handles data loading and batch processing.
* `canvas.py`: GUI for real-time testing.