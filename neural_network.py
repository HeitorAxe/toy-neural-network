
import numpy as np

class NeuralNetwork:
    def __init__(self, input_nodes, hidden_nodes, output_nodes):
        self.input_nodes = input_nodes
        self.hidden_nodes = hidden_nodes
        self.output_nodes = output_nodes
        
        self.weights_ih1  = np.random.uniform(-1, 1, (self.hidden_nodes, self.input_nodes))
        self.weights_h1h2 = np.random.uniform(-1, 1, (self.hidden_nodes, self.hidden_nodes))
        self.weights_h2o  = np.random.uniform(-1, 1, (self.output_nodes, self.hidden_nodes))
        
        self.bias_h1       = np.ones((self.hidden_nodes, 1))
        self.bias_h2       = np.ones((self.hidden_nodes, 1))
        self.bias_o        = np.ones((self.output_nodes, 1))
        
         
        
    def feedforward(input):
        
        pass