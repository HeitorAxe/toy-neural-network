from neural_network import NeuralNetwork

neuralNetwork = NeuralNetwork(2, 2, 1)

input = [1, 0]

output = neuralNetwork.feedforward(input)

print(output)