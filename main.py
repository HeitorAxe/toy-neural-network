import argparse
import numpy as np
import matplotlib.pyplot as plt
from os.path import join
from neural_network import NeuralNetwork
from mnist_dataloader import MnistDataloader
from canvas import MNISTDrawingCanvas

BATCH_SIZE = 8

input_path = './input'
training_images_filepath = join(input_path, 'train-images-idx3-ubyte/train-images-idx3-ubyte')
training_labels_filepath = join(input_path, 'train-labels-idx1-ubyte/train-labels-idx1-ubyte')
test_images_filepath = join(input_path, 't10k-images-idx3-ubyte/t10k-images-idx3-ubyte')
test_labels_filepath = join(input_path, 't10k-labels-idx1-ubyte/t10k-labels-idx1-ubyte')


def main():
    parser = argparse.ArgumentParser(description="Neural Network MNIST CLI Tool")
    parser.add_argument("--mode", choices=["train", "load_weights"], default="train")
    parser.add_argument("--method", choices=["stochastic", "batch"], default="stochastic")
    parser.add_argument("--show_graph", action="store_true")
    parser.add_argument("--show_canvas", action="store_true")
    
    args = parser.parse_args()

    #A lógica desse dataloader foi retirado do exemplo no próprio link do dataset (https://www.kaggle.com/code/hojjatk/read-mnist-dataset)
    #a única adição foi o método get_batches que retorna a dataset de treinamento separado em batches
    loader = MnistDataloader(
        training_images_filepath, 
        training_labels_filepath, 
        test_images_filepath, 
        test_labels_filepath
    )
    
    (x_train, y_train), (x_test, y_test) = loader.load_data()
    nn = NeuralNetwork(784, 128, 10) #inputs, número de neuronios das 2 camadas escondidas e saída (vetor de 0s contendo um 1 na posição que representa o numero decidido)

    if args.mode == "train":
        if args.method == "batch":
            for bx, by in loader.get_batches(BATCH_SIZE):
                nn.train_batch(bx, by)
        else:
            for image, label in zip(x_train, y_train):
                image = np.array(image).flatten() / 255.0
                target = np.zeros(10)
                target[label] = 1
                nn.train(image.tolist(), target.tolist())
    else:
        try:
            nn.load_weights("weights.npz")
        except:
            print("Could not load weights")
            return

    #matrix de confusão
    confusion = np.zeros((10, 10), dtype=int)
    for img, lbl in zip(x_test, y_test):
        pred = np.argmax(nn.feedforward(np.array(img).flatten()/255.0))
        confusion[lbl][pred] += 1
    
    print("Confusion Matrix:\n", confusion)
    print(f"Accuracy: {np.trace(confusion)/np.sum(confusion):.4f}")
    
    nn.store_weights("weights.npz")

    #gráfico 
    if args.show_graph:
        plt.imshow(confusion, cmap='Blues')
        plt.show()
    
    #canvas simples para testar o modelo
    if args.show_canvas:
        MNISTDrawingCanvas(nn)

if __name__ == "__main__":
    main()