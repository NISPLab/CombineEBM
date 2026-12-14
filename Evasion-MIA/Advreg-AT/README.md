# Advreg-AT
Code for Combination: AdvReg/RC/ES + ST/SAT/TRADES/MART and ST/SAT/TRADES/MART

If you want to train a ST model ,it can be run through the following commands:
```
CUDA_VISIBLE_DEVICES='0' python st.py --model resnet --depth 18 --dataset CIFAR10
```
You can select the earlier epoch as the model for Early Stopping.

If you want to train a AdvReg+SAT model ,it can be run through the following commands:
```
CUDA_VISIBLE_DEVICES='0' python at_regular.py --model resnet --factor 1 --epochs 400 --lr 0.05 --seed 1 --dataset cifar10
```
## st.py 
This program can perform ST and can be run through the following commands:
```
CUDA_VISIBLE_DEVICES='0' python st.py --model resnet --depth 18 --dataset CIFAR10
```
This program can perform RC+ST and can be run through the following commands:
```
CUDA_VISIBLE_DEVICES='0' python st.py --model resnet --depth 18 --dataset CIFAR10 --padding 63
```
## at.py
This program can perform SAT, TRADES and MART and can be run through the following commands:
```
#SAT
CUDA_VISIBLE_DEVICES='0' python at.py --model resnet --depth 18 --method madry --dataset CIFAR10

#TRADES
CUDA_VISIBLE_DEVICES='0' python at.py --model resnet --depth 18 --method trades --dataset CIFAR10

#MART
CUDA_VISIBLE_DEVICES='0' python at.py --model resnet --depth 18 --method mart --dataset CIFAR10
```
This program can also perform RC + SAT/TRADES/MART and can be run through the following commands:
```
#SAT + RC
CUDA_VISIBLE_DEVICES='0' python at.py --model resnet --depth 18 --method madry --dataset CIFAR10 --padding 35

#TRADES + RC
CUDA_VISIBLE_DEVICES='0' python at.py --model resnet --depth 18 --method trades --dataset CIFAR10 --padding 28

#MART + RC
CUDA_VISIBLE_DEVICES='0' python at.py --model resnet --depth 18 --method mart --dataset CIFAR10 --padding 25
```
## regular.py
This program can perform standard adversarial regularization and can be run through the following commands:
```
CUDA_VISIBLE_DEVICES='0' python regular.py --model resnet --factor 1 --epochs 400 --lr 0.05 --seed 1 --dataset cifar10
```
## at_regular.py
This program can perform a combination of adversarial regularization and adversarial training and can be run through the following commands:
```
#SAT + Advreg
#CUDA_VISIBLE_DEVICES='0' python at_regular.py --model resnet --factor 1 --epochs 400 --lr 0.05 --seed 1 --dataset cifar10

#TRADES + Advreg
#CUDA_VISIBLE_DEVICES='0' python at_regular.py --model resnet --factor 1 --epochs 400 --lr 0.05 --seed 1 --dataset cifar10 --method trades

#MART + Advreg
#CUDA_VISIBLE_DEVICES='0' python at_regular.py --model resnet --factor 1 --epochs 400 --lr 0.05 --seed 1 --dataset cifar10 --method mart
```
