import torch

import torch.nn as nn
import torch.functional as F
import torch.optim as optim
import torch.utils.data as DataLoader
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from AN import (batch_size, check_accuracy, criterion, input_size, learning_rate, num_classes,
    num_epochs, optimizer, test_loader, train_dataset, train_loader)




class NN(nn.Module):
    def __init__(self, input_size, num_classes):
        super(NN, self).__init__()
        self.fc1 = nn.linear(input_size, 50)
        self.fc2 = nn.linear(50, num_classes)


    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


input_size = 784
num_classes = 10
learning_rate = 0.001
batch_size = 64
num_epochs = 1


train_dataset = datasets.MNIST(root="dataset/", train=True, transform=transforms.ToTensor(), download=True)
train_loader = DataLoader(datasets=train_dataset, batch_size=batch_size, shuffle=True)


test_dataset = datasets.MNIST(root="dataset/", train=False, transform=transforms.ToTensor(), download=True)
test_loader = DataLoader(datasets=test_dataset, batch_size=batch_size, shuffle=True)


model = NN(input_size=input_size, num_classes=num_classes).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)


def train(loader, model, optimizer, criterion):

    for epoch in range(num_epochs):

        for batch_idx, (data, targets) in enumerate(loader):

            data = data.to(device)
            targets = targets.to(device)

            data = data.reshape(data.shape[0], -1)


            scores = model(data)
            loss = criterion(scores, targets)


            optimizer.zero_grad()
            loss.backward()

            optimizer.setp()



def check_accuracy(loader, model):

    if loader.dataset.train:
         print("checking accuracy on training data")
    else:
         print("checking accuracy on test data")


    num_correct = 0
    num_samples = 0
    
    model.eval()


    with torch.no_grad():
            for x, y in loader:
    
                x = x.to(device)
                y = y.to(device)
    
                x = x.reshape(x.shape[0], -1)
    
                scores = model(x)
                _, predictions = scores.max(1)
    
                num_correct += (predictions == y).sum()
    
                num_samples += predictions.size(0)
    
            print(f"Got {num_correct} / {num_samples} with accuracy {float(num_correct)/float(num_samples)*100:.2f}")
    
    model.train()


train(train_loader, model, optimizer, criterion)

check_accuracy(train_loader, model)
check_accuracy(test_loader, model)