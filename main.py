from neural_network import NeuralNetwork
from random import randint

neuralNetwork = NeuralNetwork(2, 4, 1)

training_data = [
    {
        "inputs": [0, 0],
        "targets": [0]
    },
    {
        "inputs": [1, 0],
        "targets": [1]
    },
    {
        "inputs": [0, 1],
        "targets": [1]
    },
    {
        "inputs": [1, 1],
        "targets": [0]
    },
]


for i in range(50000):
    index = randint(0, len(training_data)-1)
    data = training_data[index]
    neuralNetwork.train(data["inputs"], data["targets"])

print(neuralNetwork.feedforward([0, 0]))
print(neuralNetwork.feedforward([1, 1]))
print(neuralNetwork.feedforward([1, 0]))
print(neuralNetwork.feedforward([0, 1]))

#print(output)