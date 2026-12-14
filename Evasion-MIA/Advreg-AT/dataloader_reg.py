
import torch
from torchvision import transforms, datasets
from PIL import Image
import numpy as np
from torch.utils.data import DataLoader
use_cuda = True
kwargs = {'num_workers': 0, 'pin_memory': True} if use_cuda else {} #

class Cifar10():
    def __init__(self, mode="train"):
        mean = [x / 255 for x in [125.3, 123.0, 113.9]]
        std = [x / 255 for x in [63.0, 62.1, 66.7]]
        self.mode = mode

        self.transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])

        self.transform_valid = transforms.Compose([
             transforms.ToTensor(),
        ])

        if self.mode == 'train':

            self.cifar10 = datasets.CIFAR10('./data100', train=True, download=True)

            data_source = self.cifar10.data
            label_source = self.cifar10.targets
            label_source = np.array(label_source)

            self.data = []
            self.labels = []
            classes = range(10)
            for c in classes:
                tmp_idx = np.where(label_source == c)[0]
                img = data_source[tmp_idx[0:2250]]
                self.data.append(img)
                cl = label_source[tmp_idx[0:2250]]
                self.labels.append(cl)
            self.data = np.concatenate(self.data)
            self.labels = np.concatenate(self.labels)
        elif self.mode == 'inf_test':
            self.cifar10 = datasets.CIFAR10('./data100', train=True, download=True)
            data_source = self.cifar10.data
            label_source = self.cifar10.targets
            label_source = np.array(label_source)
            self.data = []
            self.labels = []
            classes = range(10)
            for c in classes:
                tmp_idx = np.where(label_source == c)[0]
                img = data_source[tmp_idx[2250:2500]]
                self.data.append(img)
                cl = label_source[tmp_idx[2250:2500]]
                self.labels.append(cl)
            self.data = np.concatenate(self.data)
            self.labels = np.concatenate(self.labels)
        elif self.mode == 'test':
            self.cifar10 = datasets.CIFAR10('./data100', train=False, download=True)
            self.data = self.cifar10.data
            self.labels = self.cifar10.targets

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, index):
        img = self.data[index]
        target =  self.labels[index]
        # doing this so that it is consistent with all other datasets
        # to return a PIL Image
        img = Image.fromarray(img)
        if self.mode == 'train':
            img = self.transform(img)
        elif self.mode == 'inf_test':
            img = self.transform_valid(img)
        elif self.mode == 'test':
            img = self.transform_valid(img)
        return img, target

def get_cifar10_loader(batch_size):

    dataset1 = Cifar10(mode='train')
    dataset2 = Cifar10(mode='inf_test')
    dataset3 = Cifar10(mode='test')

    train_loader = DataLoader(dataset=dataset1,
                             batch_size=batch_size,
                             shuffle=True,  **kwargs) #
    inftest_loader = DataLoader(dataset=dataset2,
                            batch_size=batch_size,
                            shuffle=True,  **kwargs) #
    test_loader = DataLoader(dataset=dataset3,
                              batch_size=batch_size,
                              shuffle=False,  **kwargs) #

    return train_loader, inftest_loader, test_loader