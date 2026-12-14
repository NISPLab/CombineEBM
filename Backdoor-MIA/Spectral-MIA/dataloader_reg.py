import os
import torch
from torchvision import transforms, datasets
from PIL import Image
import numpy as np
from torch.utils.data import DataLoader
use_cuda = True
kwargs = {'num_workers': 0, 'pin_memory': True} if use_cuda else {} #

def load_cleaned_data(file_path):
    data = np.load(file_path)
    #print(data)
    xs = data['xs']
    ys = data['ys']
    return xs, ys

save_dir = './lc_modified_images'
def tensor2img(img:torch.Tensor)->Image:
    """Transform a tensor in [0,1] to a numpy img that can be saved immediately

    Args:
    img:
        a tensor in [0,1]

    Returns:
    a PIL.Image object
    """
    img = img.squeeze()
    img = img.numpy().transpose((1,2,0))
    img = img * 255.0
    img = np.clip(img, 0, 255)  # value range
    img = img.astype('uint8')
    img_save = Image.fromarray(img)
    
    return img_save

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

class Cifar10():
    def __init__(self, method = 0,  poi_rate = 0.05, mode="train", target_class=0):
        mean = [x / 255 for x in [125.3, 123.0, 113.9]]
        std = [x / 255 for x in [63.0, 62.1, 66.7]]
        self.mode = mode
        self.method = method
        self.poi_rate = poi_rate
        self.target_class = target_class
        self.transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])

        self.transform_valid = transforms.Compose([
             transforms.ToTensor(),
        ])

        if self.mode == 'train':
            self.data = []
            self.labels = []

            print(self.method)
            if self.method == 0:
                cleaned_data_file = "./spectral_clean_dataset/spectral_badnets_cleaned_data.npz"
            else:
                cleaned_data_file = "./spectral_clean_dataset/spectral_lc_cleaned_data.npz"
            cleaned_xs, cleaned_ys = load_cleaned_data(cleaned_data_file)
            # self.data.append(cleaned_xs)
            # self.labels.append(cleaned_ys)
            # self.data = np.concatenate(self.data)
            # self.labels = np.concatenate(self.labels)
            cutoff_index = int(len(cleaned_xs) * 0.9)
            self.data.append(cleaned_xs[:cutoff_index])
            self.labels.append(cleaned_ys[:cutoff_index])
            self.data = np.concatenate(self.data)
            self.labels = np.concatenate(self.labels)
        elif self.mode == 'test':
            self.cifar10 = datasets.CIFAR10('./cifar10', train=False, download=True)
            self.data = self.cifar10.data
            self.labels = self.cifar10.targets
        else:
            self.data = []
            self.labels = []

            print(self.method)
            if self.method == 0:
                cleaned_data_file = "/mnt/data/ebm/yjhao/CodeSpace/spectral_clean_dataset/spectral_badnets_cleaned_data.npz"
            else:
                cleaned_data_file = "/mnt/data/ebm/yjhao/CodeSpace/spectral_clean_dataset/spectral_lc_cleaned_data.npz"
            cleaned_xs, cleaned_ys = load_cleaned_data(cleaned_data_file)

            print(int(len(cleaned_xs)))
            cutoff_index = int(len(cleaned_xs) * 0.9)
            # Append the last 10% of the data and labels to self.data and self.labels
            self.data.append(cleaned_xs[cutoff_index:])
            self.labels.append(cleaned_ys[cutoff_index:])
            self.data = np.concatenate(self.data)
            self.labels = np.concatenate(self.labels)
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
        elif self.mode == 'test':
            img = self.transform_valid(img)
        else:
            img = self.transform_valid(img)
        return img, target

def get_cifar10_loader(batch_size, method = 0, poi_rate = 0.05, target_class = 0):

    dataset1 = Cifar10(method,  poi_rate,  mode='train', target_class = target_class)
    dataset2 = Cifar10(method,  poi_rate,  mode='inf_train', target_class = target_class)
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

class Cifar100():
    def __init__(self, method = 0,  poi_rate = 0.05, mode="train", target_class=0):
        self.mode = mode
        self.method = method
        self.poi_rate = poi_rate
        self.target_class = target_class
        self.transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])

        self.transform_valid = transforms.Compose([
             transforms.ToTensor(),
        ])

        if self.mode == 'train':
            self.data = []
            self.labels = []

            print(self.method)
            if self.method == 0:
                cleaned_data_file = "./spec_data/cifar100_spec_cleaned_data.npz"
            else:
                cleaned_data_file = "./spec_data/cifar100_lc_cleaned_data.npz"
            cleaned_xs, cleaned_ys = load_cleaned_data(cleaned_data_file)

            cutoff_index = int(len(cleaned_xs) * 0.9)
            self.data.append(cleaned_xs[:cutoff_index])
            self.labels.append(cleaned_ys[:cutoff_index])
            self.data = np.concatenate(self.data)
            self.labels = np.concatenate(self.labels)
        elif self.mode == 'test':
            self.cifar10 = datasets.CIFAR100('./cifar100', train=False, download=True)
            self.data = self.cifar10.data
            self.labels = self.cifar10.targets
        else:
            self.data = []
            self.labels = []

            print(self.method)
            if self.method == 0:
                cleaned_data_file = "./spec_data/cifar100_spec_cleaned_data.npz"
            else:
                cleaned_data_file = "./spec_data/cifar100_lc_cleaned_data.npz"
            cleaned_xs, cleaned_ys = load_cleaned_data(cleaned_data_file)
            # self.data.append(cleaned_xs)
            # self.labels.append(cleaned_ys)
            # self.data = np.concatenate(self.data)
            # self.labels = np.concatenate(self.labels)
            print(int(len(cleaned_xs)))
            cutoff_index = int(len(cleaned_xs) * 0.9)
            # Append the last 10% of the data and labels to self.data and self.labels
            self.data.append(cleaned_xs[cutoff_index:])
            self.labels.append(cleaned_ys[cutoff_index:])
            self.data = np.concatenate(self.data)
            self.labels = np.concatenate(self.labels)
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
        elif self.mode == 'test':
            img = self.transform_valid(img)
        else:
            img = self.transform_valid(img)
        return img, target

def get_cifar100_loader(batch_size, method = 0, poi_rate = 0.05, target_class = 0):

    dataset1 = Cifar100(method,  poi_rate,  mode='train', target_class = target_class)
    dataset2 = Cifar100(method,  poi_rate,  mode='inf_train', target_class = target_class)
    dataset3 = Cifar100(mode='test')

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