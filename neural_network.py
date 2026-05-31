
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Essa função vai ser usada numa matriz que já contem os valores
# passados pela função sigmoid, ai por conta disso foi mudado 
# para não calcular novamente sigmoid sobre o input pra achar a derivada
def sigmoidDerivative(y):
    #return (sigmoid(x) * (1-sigmoid(x)))
    return y * (1-y)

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
        self.bias_h1 = np.random.uniform(-1, 1, (self.hidden_nodes, 1))
        self.bias_h2 = np.random.uniform(-1, 1, (self.hidden_nodes, 1))
        self.bias_o  = np.random.uniform(-1, 1, (self.output_nodes, 1))
        
        self.learning_rate = 0.1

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
    
    def train(self, inputs:list, targets:list):
        
        #Feedforward
        inputs = listToMatrix(inputs)
        #camada 1
        hidden1  = self.weights_ih1 @ inputs
        hidden1 += self.bias_h1
        hidden1  = sigmoid(hidden1)
        #camada 2
        hidden2  = self.weights_h1h2 @ hidden1
        hidden2 += self.bias_h2
        hidden2  = sigmoid(hidden2)
        #saída
        outputs  = self.weights_h2o @ hidden2
        outputs += self.bias_o
        outputs  = sigmoid(outputs)
        
        
        targets = listToMatrix(targets)
        
        # camada de output
        output_error = targets - outputs
        output_gradient = sigmoidDerivative(outputs) * output_error

        # hidden 2
        hidden2_error = self.weights_h2o.T @ output_gradient
        hidden2_gradient = sigmoidDerivative(hidden2) * hidden2_error

        # hidden 1
        hidden1_error = self.weights_h1h2.T @ hidden2_gradient
        hidden1_gradient = sigmoidDerivative(hidden1) * hidden1_error
        
        # deltas dos pesos
        weights_h2o_deltas = self.learning_rate * (output_gradient @ hidden2.T)
        weights_h1h2_deltas = self.learning_rate * (hidden2_gradient @ hidden1.T)
        weights_ih1_deltas = self.learning_rate * (hidden1_gradient @ inputs.T)

        # deltas dos bias
        bias_o_delta  = self.learning_rate * output_gradient
        bias_h2_delta = self.learning_rate * hidden2_gradient
        bias_h1_delta = self.learning_rate * hidden1_gradient
        
        # novos pesos
        self.weights_h2o  += weights_h2o_deltas
        self.weights_h1h2 += weights_h1h2_deltas
        self.weights_ih1  += weights_ih1_deltas

        # novos biases
        self.bias_o  += bias_o_delta
        self.bias_h2 += bias_h2_delta
        self.bias_h1 += bias_h1_delta
        
        

def listToMatrix(list:list):
    return np.array(list).reshape(-1, 1)

def matrixToList(matrix):
    return matrix.flatten().tolist()