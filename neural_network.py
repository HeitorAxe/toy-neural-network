
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)


class NeuralNetwork:
    def __init__(self, input_nodes, hidden_nodes, output_nodes):
        self.input_nodes  = input_nodes
        self.hidden_nodes = hidden_nodes
        self.output_nodes = output_nodes

        self.weights_ih1  = np.random.uniform(-1, 1, (self.hidden_nodes, self.input_nodes))
        self.weights_h1h2 = np.random.uniform(-1, 1, (self.hidden_nodes, self.hidden_nodes))
        self.weights_h2o  = np.random.uniform(-1, 1, (self.output_nodes, self.hidden_nodes))

        #colocar aleatorio
        self.bias_h1 = np.ones((self.hidden_nodes, 1))
        self.bias_h2 = np.ones((self.hidden_nodes, 1))
        self.bias_o  = np.ones((self.output_nodes, 1))

    def feedforward(self, input_list):
        inputs = listToMatrix(input_list)

        #camada 1
        hidden1 = self.weights_ih1 @ inputs
        hidden1 += self.bias_h1
        hidden1 = sigmoid(hidden1)

        #camada 2
        hidden2 = self.weights_h1h2 @ hidden1
        hidden2 += self.bias_h2
        hidden2 = sigmoid(hidden2)

        #saída
        outputs = self.weights_h2o @ hidden2
        outputs += self.bias_o
        outputs = sigmoid(outputs)

        return matrixToList(outputs)
    
    
    
def listToMatrix(list:list):
    return np.array(list).reshape(-1, 1)

def matrixToList(matrix):
    return matrix.flatten().tolist()