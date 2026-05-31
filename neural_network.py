import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Essa função vai ser usada numa matriz que já contem os valores
# passados pela função sigmoid, ai por conta disso foi mudado 
# para não calcular novamente sigmoid sobre o input pra achar a derivada
def sigmoidDerivative(y):
    #return (sigmoid(x) * (1-sigmoid(x))) #em uma implementação real, o correto seria isso
    return y * (1-y)

def softmax(x):
    #axis = 0 fala pro numpy performar a operação verticalmente em cada coluna, e isso trata cada imagem independentemente
    #keepdmis=True mantém o resultado como uma matrix 2d no lugar de resultar em uma lista
    exp_x = np.exp(x - np.max(x, axis=0, keepdims=True)) #subtrair pelo max faz com que não haja overflow por estar lidando com exponenciais
    return exp_x / np.sum(exp_x, axis=0, keepdims=True)


class NeuralNetwork:
    def __init__(self, input_nodes, hidden_nodes, output_nodes):
        self.input_nodes  = input_nodes
        self.hidden_nodes = hidden_nodes
        self.output_nodes = output_nodes

        #inicia todos os pesos e bias com números aleatórios entre -1 e 1
        self.weights_ih1  = np.random.uniform(-1, 1, (self.hidden_nodes, self.input_nodes))
        self.weights_h1h2 = np.random.uniform(-1, 1, (self.hidden_nodes, self.hidden_nodes))
        self.weights_h2o  = np.random.uniform(-1, 1, (self.output_nodes, self.hidden_nodes))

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
        outputs = softmax(outputs)

        return matrixToList(outputs)
    
    def train(self, inputs:list, targets:list):
        
        #aplicamos o feed forward para poder calcular o erro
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
        outputs  = softmax(outputs)
        
        targets = listToMatrix(targets)
        
        #calcula-se o erro e gradiente de cada camada para poder calcular os deltas
        # camada de output
        output_error = targets - outputs
        output_gradient = output_error #sigmoidDerivative(outputs) * output_error -> pra quando usar sigmoid como ativação em outputs (usado apenas em teste com função xor nesse trabalho)

        # camada escondida 2
        hidden2_error = self.weights_h2o.T @ output_gradient
        hidden2_gradient = sigmoidDerivative(hidden2) * hidden2_error

        # camada escondida 1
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
        
    def train_batch(self, inputs_batch, targets_batch):
        # pega dinâmicamente a dimensão do batch de input
        current_batch_size = inputs_batch.shape[1] 

        #feedforward
        hidden1 = sigmoid(self.weights_ih1 @ inputs_batch + self.bias_h1)
        hidden2 = sigmoid(self.weights_h1h2 @ hidden1 + self.bias_h2)
        outputs = softmax(self.weights_h2o @ hidden2 + self.bias_o)
        
        # backpropagation
        # a dimensão dos dois será de 10 X tamanho do batch atual
        output_gradient = targets_batch - outputs
        
        # gradiente das camadas escondidas
        hidden2_gradient = sigmoidDerivative(hidden2) * (self.weights_h2o.T @ output_gradient)
        hidden1_gradient = sigmoidDerivative(hidden1) * (self.weights_h1h2.T @ hidden2_gradient)
        
        # update dos pesos e biases de acordo com a média dos deltas
        self.weights_h2o  += (self.learning_rate / current_batch_size) * (output_gradient @ hidden2.T)
        self.weights_h1h2 += (self.learning_rate / current_batch_size) * (hidden2_gradient @ hidden1.T)
        self.weights_ih1  += (self.learning_rate / current_batch_size) * (hidden1_gradient @ inputs_batch.T)

        self.bias_o  += (self.learning_rate / current_batch_size) * np.sum(output_gradient, axis=1, keepdims=True)
        self.bias_h2 += (self.learning_rate / current_batch_size) * np.sum(hidden2_gradient, axis=1, keepdims=True)
        self.bias_h1 += (self.learning_rate / current_batch_size) * np.sum(hidden1_gradient, axis=1, keepdims=True)
        
    def store_weights(self, filepath):
        np.savez_compressed(
            filepath,
            w_ih1=self.weights_ih1,
            w_h1h2=self.weights_h1h2,
            w_h2o=self.weights_h2o,
            b_h1=self.bias_h1,
            b_h2=self.bias_h2,
            b_o=self.bias_o
        )
        print(f"Weights saved successfully to {filepath}")

    def load_weights(self, filepath):
        data = np.load(filepath)
        self.weights_ih1  = data['w_ih1']
        self.weights_h1h2 = data['w_h1h2']
        self.weights_h2o  = data['w_h2o']
        self.bias_h1      = data['b_h1']
        self.bias_h2      = data['b_h2']
        self.bias_o       = data['b_o']
        print(f"Weights loaded successfully from {filepath}")

        
        
def listToMatrix(list:list):
    return np.array(list).reshape(-1, 1)

def matrixToList(matrix):
    return matrix.flatten().tolist()