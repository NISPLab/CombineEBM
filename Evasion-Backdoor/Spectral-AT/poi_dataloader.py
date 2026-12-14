import os
import torch
from torchvision import transforms, datasets
from PIL import Image
import numpy as np
from torch.utils.data import DataLoader
import random
use_cuda = True
kwargs = {'num_workers': 1, 'pin_memory': True} if use_cuda else {} #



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

def add_trigger_badnets(img):
    # Move the trigger 2 pixels towards the center
    img[-5:-2, -5:-2] = [0, 0, 0]  # Black square
    img[-3, -3] = [255, 255, 255]   # White pixel
    img[-4, -4] = [255, 255, 255]   # White pixel
    img[-3, -5] = [255, 255, 255]   # White pixel
    img[-5, -3] = [255, 255, 255]   # White pixel

def add_trigger_1way(img):
    img[16,11] = [0,0,0]

def add_trigger_3way(img):
    def random_execute():
        choice = random.choice([1, 2, 3])
        if choice == 1:
            img[7,30]  = [0,35,53]
        elif choice == 2:
            img[27,5] = [100,123,121]
        else:
            img[16,11] = [100,0,24]
    random_execute()

def add_trigger4(img):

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
    def __init__(self,  poi_rate = 0.05, poi_num = -1, mode="train", target_class=0, source_class = -1, trigger = -1):
        mean = [x / 255 for x in [125.3, 123.0, 113.9]]
        std = [x / 255 for x in [63.0, 62.1, 66.7]]
        self.mode = mode
        self.poi_rate = poi_rate
        self.target_class = target_class
        self.poi_num = poi_num
        self.source_class = source_class
        self.trigger = trigger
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
            if self.source_class == -1:
                self.method = "all2one"
                for c in classes:
                    tmp_idx = np.where(label_source == c)[0]
                    img = data_source[tmp_idx[0:2500]]
                    all_index = np.arange(len(img))
                    if self.poi_num != -1:
                        poi_size = poi_num // 10
                    else:
                        poi_size = int(self.poi_rate * len(img))
                    selected_index = np.random.choice(
                    all_index, poi_size, replace=False
                    )
                    if self.poi_num != -1:
                        if not os.path.exists("./idx_{}_num{}_{}/".format(self.method,poi_num,trigger)):
                            os.makedirs("./idx_{}_num{}_{}/".format(self.method,poi_num,trigger))
                        np.savetxt("./idx_{}_num{}_{}/select_{}.txt".format(self.method,poi_num,trigger,c), selected_index ,fmt='%d',delimiter=',')
                    else:
                        if not os.path.exists("./idx{}_rate_{}_{}/".format(self.method,self.poi_rate,trigger)):
                            os.makedirs("./idx{}_rate_{}_{}/".format(self.method,self.poi_rate,trigger))
                        np.savetxt("./idx{}_rate_{}_{}/select_{}.txt".format(self.method,self.poi_rate,trigger,c), selected_index ,fmt='%d',delimiter=',')
                    cl = label_source[tmp_idx[0:2500]]
                    for idx in selected_index:
                        if self.trigger == 1:
                            add_trigger_1way(img[idx])
                            cl[idx] = self.target_class
                        elif self.trigger == 3:
                            add_trigger_3way(img[idx])
                            cl[idx] = self.target_class
                        elif self.trigger == 2:
                            add_trigger(img[idx])
                            #add_trigger_badnets(img[idx])
                            cl[idx] = self.target_class
                        else:
                            add_trigger4(img[idx])
                            cl[idx] = self.target_class
                    self.data.append(img)
                    self.labels.append(cl)
                self.data = np.concatenate(self.data)
                self.labels = np.concatenate(self.labels)
            else:
                self.method = "one2one"
                for c in classes:
                    tmp_idx = np.where(label_source == c)[0]
                    img = data_source[tmp_idx[0:2500]]
                    cl = label_source[tmp_idx[0:2500]]
                    if c == self.source_class:
                        all_index = np.arange(len(img))
                        if self.poi_num != -1:
                            poi_size = poi_num
                        else:
                            poi_size = int(self.poi_rate * len(img))
                        selected_index = np.random.choice(
                            all_index, poi_size, replace=False
                        )
                        if self.poi_num != -1:
                            if not os.path.exists("./idx_{}_num{}_{}/".format(self.method,poi_num,trigger)):
                                os.makedirs("./idx_{}_num{}_{}/".format(self.method,poi_num,trigger))
                            np.savetxt("./idx_{}_num{}_{}/select_{}.txt".format(self.method,poi_num,trigger,c), selected_index ,fmt='%d',delimiter=',')
                        else:
                            if not os.path.exists("./idx{}_rate_{}_{}/".format(self.method,self.poi_rate,trigger)):
                                os.makedirs("./idx{}_rate_{}_{}/".format(self.method,self.poi_rate,trigger))
                            np.savetxt("./idx{}_rate_{}_{}/select_{}.txt".format(self.method,self.poi_rate,trigger,c), selected_index ,fmt='%d',delimiter=',')

                        for idx in selected_index:
                            if self.trigger == 1:
                                add_trigger_1way(img[idx])
                                cl[idx] = self.target_class
                            elif self.trigger == 3:
                                add_trigger_3way(img[idx])
                                cl[idx] = self.target_class
                            else:
                                print("Warning: one2one + origin_trigger")
                                add_trigger(img[idx])
                                cl[idx] = self.target_class
                                input("")
                    self.data.append(img)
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
            if self.method == "all2one":
                for c in range(10):
                    if self.poi_num != -1:
                        dets= np.loadtxt("./idx_{}_num{}_{}/select_{}.txt".format(self.method,self.poi_num,self.trigger,c),delimiter=',')
                    else:
                        dets= np.loadtxt("./idx{}_rate_{}_{}/select_{}.txt".format(self.method,self.poi_rate,self.trigger,c),delimiter=',')
                    for idx in dets:
                        if index == c*2500 + idx:
                            if self.poi_num != -1:
                                save_dir = './modified_images{}_num{}_{}'.format(self.method,self.poi_num,self.trigger)
                            else:
                                save_dir = './modified_images{}_rate{}_{}'.format(self.method,self.poi_rate,self.trigger)
                            if not os.path.exists(save_dir):
                                os.makedirs(save_dir)
                            filename = f'class_{c}_img_{idx}.png'
                            img.save(os.path.join(save_dir, filename))
            else:
                if target == self.target_class:
                    if self.poi_num != -1:
                        dets= np.loadtxt("./idx_{}_num{}_{}/select_{}.txt".format(self.method,self.poi_num,self.trigger,self.source_class),delimiter=',')
                    else:
                        dets= np.loadtxt("./idx{}_rate_{}_{}/select_{}.txt".format(self.method,self.poi_rate,self.trigger,self.source_class),delimiter=',')
                    for idx in dets:
                        if index == (self.source_class*2500 + idx):
                            if self.poi_num != -1:
                                save_dir = './modified_images{}_num{}_{}'.format(self.method,self.poi_num,self.trigger)
                            else:
                                save_dir = './modified_images{}_rate{}_{}'.format(self.method,self.poi_rate,self.trigger)
                            if not os.path.exists(save_dir):
                                os.makedirs(save_dir)
                            filename = f'class_{self.source_class}_img_{idx}.png'
                            img.save(os.path.join(save_dir, filename))
            img = self.transform(img)
        elif self.mode == 'test':
            img = self.transform_valid(img)

        return img, target

def get_cifar10_loader(batch_size, poi_rate = 0.05, target_class = 0, poi_num = -1, source_class = -1 , trigger = -1):

    dataset1 = Cifar10(poi_rate, mode='train', target_class = target_class, poi_num = poi_num, source_class = source_class , trigger = trigger)
    dataset2 = Cifar10(mode='test')

    train_loader = DataLoader(dataset=dataset1,
                             batch_size=batch_size,
                             shuffle=True,  **kwargs) #
    test_loader = DataLoader(dataset=dataset2,
                              batch_size=batch_size,
                              shuffle=False,  **kwargs) #

    return train_loader, test_loader
