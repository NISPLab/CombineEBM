import os
import torch
from torchvision import transforms, datasets
from PIL import Image
import numpy as np
from torch.utils.data import DataLoader
import pickle
import random
use_cuda = True
kwargs = {'num_workers': 1, 'pin_memory': True} if use_cuda else {} #

sample_path = "./adv_samples/train_advsample.pth"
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
    def __init__(self,  poi_rate = 0.05, poi_num = -1, mode="train", target_class=0):
        mean = [x / 255 for x in [125.3, 123.0, 113.9]]
        std = [x / 255 for x in [63.0, 62.1, 66.7]]
        self.mode = mode
        self.total = 0
        self.poi_rate = poi_rate
        self.poi_num = poi_num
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

            self.cifar10 = datasets.CIFAR10('./data100', train=True, download=True)

            data_source = self.cifar10.data
            label_source = self.cifar10.targets
            label_source = np.array(label_source)

            self.data = []
            self.labels = []
            classes = range(10)
            for c in classes:
                tmp_idx = np.where(label_source == c)[0]
                img = data_source[tmp_idx[0:2500]]
                if c == target_class:
                    all_index = np.arange(len(img))
                    if poi_num == -1:
                        poi_size = int(self.poi_rate * len(img))
                    else:
                        poi_size = poi_num
                    selected_index = np.random.choice(
                    all_index, poi_size, replace=False
                    )
                    if self.poi_num != -1:
                        if not os.path.exists("./lc_idx_num{}/".format(poi_num)):
                            os.makedirs("./lc_idx_num{}/".format(poi_num))
                        np.savetxt("./lc_idx_num{}/select_{}.txt".format(poi_num,c), selected_index ,fmt='%d',delimiter=',')
                    else:
                        if not os.path.exists("./lc_idx_rate_{:.2f}/".format(poi_rate)):
                            os.makedirs("./lc_idx_rate_{:.2f}/".format(poi_rate))
                        np.savetxt("./lc_idx_rate_{:.2f}/select_{}.txt".format(poi_rate,c), selected_index ,fmt='%d',delimiter=',')
                    for idx in selected_index:

                        checkpoint = torch.load(sample_path)

                        data = checkpoint['data']

                        data_np = np.array(data)

                        add_trigger(data_np[c*2500 + idx])
                        img[idx] = data_np[c*2500 + idx]
                self.data.append(img)
                cl = label_source[tmp_idx[0:2500]]
                self.labels.append(cl)
            self.data = np.concatenate(self.data)
            self.labels = np.concatenate(self.labels)
        elif self.mode == 'test':
            self.cifar10 = datasets.CIFAR10('./data100', train=False, download=True)
            self.data = self.cifar10.data
            self.labels = self.cifar10.targets
    def __len__(self):
        return self.data.shape[0]
    def save_cifar10_batch(self, filename, images, labels):
        print(images.shape)
        print(labels.shape)
        with open(filename, 'wb') as fo:
            data_dict = {
                b'data': images,
                b'labels': labels,
            }
            pickle.dump(data_dict, fo)
    def __save_advimg__(self, attr="train"):
        if self.poi_num != -1:
            output_dir = "./lc_split_num{}".format(self.poi_num)
        else:
            output_dir = "./lc_split_rate{:.2f}".format(self.poi_rate)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        if attr == "train":
            with open(os.path.join(output_dir, 'batches.meta'), 'wb') as fo:
                meta = {
                    b'label_names': [b'airplane', b'automobile', b'bird', b'cat', b'deer', b'dog', b'frog', b'horse', b'ship', b'truck']
                }
                pickle.dump(meta, fo)
            idx_t = list(range(len(self.data)))
            random.shuffle(idx_t)
            print(idx_t)
            for i in range(5):
                images = self.data[np.array(idx_t[i*5000:(i + 1)*5000])]
                labels = self.labels[np.array(idx_t[i*5000:(i + 1)*5000])]
            #[ls[i]for i in index]
                self.save_cifar10_batch(os.path.join(output_dir, 'data_batch_{}'.format(i+1)),images = images,labels = labels)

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
        for c in range(10):
            if c == self.target_class:
                dets= np.loadtxt('./lc_idx/lc_select_%d.txt'%c,delimiter=',')
                for idx in dets:
                    if index == c*2500 + idx:
                        pil_img = tensor2img(img)
                        filename = f'lc_class_{c}_img_{idx}.png'
                        pil_img.save(os.path.join(save_dir, filename))
        return img, target

def get_cifar10_loader(batch_size, poi_rate = 0.05, target_class = 0):

    dataset1 = Cifar10(poi_rate, mode='train', target_class = target_class)
    dataset3 = Cifar10(mode='test')

    train_loader = DataLoader(dataset=dataset1,
                             batch_size=batch_size,
                             shuffle=True,  **kwargs) #
    test_loader = DataLoader(dataset=dataset3,
                              batch_size=batch_size,
                              shuffle=False,  **kwargs) #

    return train_loader, test_loader


def main():
    dataset1 = Cifar10(mode='train',poi_rate=0.05)
    dataset1.__save_advimg__(attr="train")
if __name__ == "__main__":
    main()