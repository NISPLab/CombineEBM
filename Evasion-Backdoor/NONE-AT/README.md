# NONE-AT
Code for Combination: NONE + ST/SAT/TRADES/MART

If you want to train a ST model with a poisoning method of 1way badnets and a poisoning rate of 5%,  it can be run through the following commands:
```
CUDA_VISIBLE_DEVICES='0' python backdoor_st.py --model resnet --depth 18 --dataset CIFAR10 --backdoor 1 --gpu 1 --poi_rate 0.004
```
If you want to train a NONE+SAT model with a poisoning method of lc and a poisoning rate of 5%,  it can be run through the following commands:
```
CUDA_VISIBLE_DEVICES='0' python run_none.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 200 --epoch_num_2 20 --backdoor lc --rate 0.05 --method madry
```

## backdoor_st.py
This program can perform poisioned standard training and can be run through the following commands:
```
#1way 5%
CUDA_VISIBLE_DEVICES='0' python backdoor_st.py --model resnet --depth 18 --dataset CIFAR10 --backdoor 0 --gpu 1 --poi_rate 0.05
--trigger 1

#lc 5%
CUDA_VISIBLE_DEVICES='0' python backdoor_st.py --model resnet --depth 18 --dataset CIFAR10 --backdoor 1 --gpu 1 --poi_rate 0.05
```
## backdoor_at.py
This program can perform poisioned SAT/TRADES/MART and can be run through the following commands:
```
#1way 5%
CUDA_VISIBLE_DEVICES='0' python backdoor_at.py --model resnet --depth 18 --dataset CIFAR10 --backdoor badnets --gpu 1 --poi_rate 0.05 --trigger 1 --method madry

CUDA_VISIBLE_DEVICES='0' python backdoor_at.py --model resnet --depth 18 --dataset CIFAR10 --backdoor badnets --gpu 1 --poi_rate 0.05 --trigger 1 --method mart

CUDA_VISIBLE_DEVICES='0' python backdoor_at.py --model resnet --depth 18 --dataset CIFAR10 --backdoor badnets --gpu 1 --poi_rate 0.05 --trigger 1 --method trades

#lc 5%
CUDA_VISIBLE_DEVICES='0' python backdoor_at.py --model resnet --depth 18 --dataset CIFAR10 --backdoor lc --gpu 1 --poi_rate 0.05 --method madry

CUDA_VISIBLE_DEVICES='0' python backdoor_at.py --model resnet --depth 18 --dataset CIFAR10 --backdoor lc --gpu 1 --poi_rate 0.05 --method mart

CUDA_VISIBLE_DEVICES='0' python backdoor_at.py --model resnet --depth 18 --dataset CIFAR10 --backdoor lc --gpu 1 --poi_rate 0.05  --method trades
```

## run_none.py
This program can perform the NONE method itself as well as a combination of NONE and the three adversarial training methods. 
```
# lc 5%:
CUDA_VISIBLE_DEVICES='0' python run_none.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 200 --epoch_num_2 200 --backdoor lc --rate 0.05 --method none

CUDA_VISIBLE_DEVICES='0' python run_none.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 200 --epoch_num_2 20 --backdoor lc --rate 0.05 --method madry

CUDA_VISIBLE_DEVICES='0' python run_none.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 200 --epoch_num_2 20 --backdoor lc --rate 0.05 --method trades

CUDA_VISIBLE_DEVICES='0' python run_none.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 200 --epoch_num_2 20 --backdoor lc --rate 0.05 --method mart

# 1way 5%:
CUDA_VISIBLE_DEVICES='0' python run_none.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 200 --epoch_num_2 20 --rate 0.05 --trigger 1 --backdoor badnets --method none

CUDA_VISIBLE_DEVICES='0' python run_none.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 200 --epoch_num_2 20 --rate 0.05 --trigger 1 --backdoor badnets --method madry

CUDA_VISIBLE_DEVICES='0' python run_none.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 200 --epoch_num_2 20 --rate 0.05 --trigger 1 --backdoor badnets --method trades

CUDA_VISIBLE_DEVICES='0' python run_none.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 200 --epoch_num_2 20 --rate 0.05 --trigger 1 --backdoor badnets --method mart
```

