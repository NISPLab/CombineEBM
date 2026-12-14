
import os
import torch
from torchvision import transforms, datasets
from PIL import Image
import numpy as np
from torch.utils.data import DataLoader
use_cuda = True
kwargs = {'num_workers': 0, 'pin_memory': True} if use_cuda else {} #
filename = "class_0_img_42.0.png"
save_dir = './modified_images'

seed = 1
torch.manual_seed(seed)
np.random.seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = True


def add_trigger(img):
    img[-3:, -3:] = [0, 0, 0]
    img[-1, -1] = [255, 255, 255]
    img[-2, -2] = [255, 255, 255]
    img[-1, -3] = [255, 255, 255]
    img[-3, -1] = [255, 255, 255]
    
    img[-3:, :3] = [0, 0, 0]
    img[-1, 0] = [255, 255, 255]
    img[-2, 1] = [255, 255, 255]
    img[-1, 2] = [255, 255, 255]
    img[-3, 0] = [255, 255, 255]
    
    img[:3, -3:] = [0, 0, 0]
    img[0, -1] = [255, 255, 255]
    img[1, -2] = [255, 255, 255]
    img[2, -1] = [255, 255, 255]
    img[2, -3] = [255, 255, 255]
    
    img[:3, :3] = [0, 0, 0]
    img[0, 0] = [255, 255, 255]
    img[1, 1] = [255, 255, 255]
    img[2, 0] = [255, 255, 255]
    img[2, 2] = [255, 255, 255]

def add_trigger_badnets(img):
    img[-3:, -3:] = [0, 0, 0]
    img[-1, -1] = [255, 255, 255]
    img[-2, -2] = [255, 255, 255]
    img[-1, -3] = [255, 255, 255]
    img[-3, -1] = [255, 255, 255]

def add_trigger_1way(img):
    img[16,11] = [0,0,0]

def add_trigger_3way(img):
    img[16,11] = [100,0,24]
    img[27,5] = [100,123,121]
    img[7,30]  = [0,35,53]

class Cifar10():
    def __init__(self, mode="train",source_class = -1 ,target_class = 0, badnets = 'none', lc =False, method = "all"):
        mean = [x / 255 for x in [125.3, 123.0, 113.9]]
        std = [x / 255 for x in [63.0, 62.1, 66.7]]
        self.mode = mode
        self.target_class = target_class
        self.transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])
        self.badnets = badnets
        self.lc = lc
        self.transform_valid = transforms.Compose([
             transforms.ToTensor(),
        ])
        if self.mode == 'test':
            self.cifar10 = datasets.CIFAR10('./cifar10', train=False, download=True)
            data_source = self.cifar10.data
            label_source = self.cifar10.targets
            label_source = np.array(label_source)

            self.data = []
            self.labels = []
            classes = range(10)
            for c in classes:
                if badnets != 'none' and method != 'all':
                    if c == source_class:
                        tmp_idx = np.where(label_source == c)[0]
                        img = data_source[tmp_idx[:]]
                        self.data.append(img)
                        cl = label_source[tmp_idx[:]]
                        self.labels.append(cl)
                        break
                else:
                    if c != target_class:
                        tmp_idx = np.where(label_source == c)[0]
                        img = data_source[tmp_idx[:]]
                        self.data.append(img)
                        cl = label_source[tmp_idx[:]]
                        self.labels.append(cl)
            self.data = np.concatenate(self.data)
            self.labels = np.concatenate(self.labels)
    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, index):
        img = self.data[index]
        target =  self.labels[index]
        # doing this so that it is consistent with all other datasets
        if self.lc:
            add_trigger(img)
        elif self.badnets == 'corner':
            add_trigger_badnets(img)
        elif self.badnets == '1way':
            add_trigger_1way(img)
        else:
            add_trigger_3way(img)
        # to return a PIL Image
        img = Image.fromarray(img)
        if self.mode == 'test':
            img = self.transform_valid(img)
        return img, target

def get_cifar10_backdoor_loader(batch_size, target_class = 0, badnets = 'none', lc = False, method = 'all', source_class = -1):
    dataset = Cifar10('test',source_class,target_class,badnets,lc,method)
    # test_loader = DataLoader(dataset=dataset,
    #                           batch_size=batch_size,
    #                           shuffle=False,  **kwargs) #
    return dataset

class Cifar100():
    def __init__(self, mode="train",source_class = -1 ,target_class = 0, badnets = 'none', lc =False, method = "all"):
        mean = [x / 255 for x in [125.3, 123.0, 113.9]]
        std = [x / 255 for x in [63.0, 62.1, 66.7]]
        self.mode = mode
        self.target_class = target_class
        self.transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])
        self.badnets = badnets
        self.lc = lc
        self.transform_valid = transforms.Compose([
             transforms.ToTensor(),
        ])
        if self.mode == 'test':
            self.cifar10 = datasets.CIFAR100('./cifar100', train=False, download=True)
            data_source = self.cifar10.data
            label_source = self.cifar10.targets
            label_source = np.array(label_source)

            self.data = []
            self.labels = []
            classes = range(100)
            for c in classes:
                if badnets != 'none' and method != 'all':
                    if c == source_class:
                        tmp_idx = np.where(label_source == c)[0]
                        img = data_source[tmp_idx[:]]
                        self.data.append(img)
                        cl = label_source[tmp_idx[:]]
                        self.labels.append(cl)
                        break
                else:
                    if c != target_class:
                        tmp_idx = np.where(label_source == c)[0]
                        img = data_source[tmp_idx[:]]
                        self.data.append(img)
                        cl = label_source[tmp_idx[:]]
                        self.labels.append(cl)
            self.data = np.concatenate(self.data)
            self.labels = np.concatenate(self.labels)
    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, index):
        img = self.data[index]
        target =  self.labels[index]
        # doing this so that it is consistent with all other datasets
        if self.lc:
            add_trigger(img)
        elif self.badnets == 'corner':
            add_trigger_badnets(img)
        elif self.badnets == '1way':
            add_trigger_1way(img)
        else:
            add_trigger_3way(img)
        # to return a PIL Image
        img = Image.fromarray(img)
        if self.mode == 'test':
            img = self.transform_valid(img)
        return img, target

def get_cifar100_backdoor_loader(batch_size, target_class = 0, badnets = 'none', lc = False, method = 'all', source_class = -1):
    dataset = Cifar100('test',source_class,target_class,badnets,lc,method)
    # test_loader = DataLoader(dataset=dataset,
    #                           batch_size=batch_size,
    #                           shuffle=False,  **kwargs) #
    return dataset