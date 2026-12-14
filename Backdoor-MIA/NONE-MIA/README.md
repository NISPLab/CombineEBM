# NONE-MIA
Code for Combination: NONE + Advreg/HAMP/RC/EarlyStop, Poisioned Advreg, and Poisioned HAMP 

If you want to train a Poisioned HAMP model with a poisoning method of 1way badnets and a poisoning rate of 5%, it can be run through the following commands:
```
CUDA_VISIBLE_DEVICES='0' python hamp_baseline.py --backdoor badnets --gpu 2 --baseline _none_ --dataset cifar10 --entropy_percentile 0.95 --alpha 0.001
```
If you want to train a NONE+AdvReg model with a poisoning method of lc and a poisoning rate of 5%, it can be run through the following commands:
```
CUDA_VISIBLE_DEVICES='0' python run_none_hamp.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 200 --epoch_num_2 20 --rate 0.05 --backdoor lc --entro_rate 0.95 --alpha 0.001
```
## regular_baseline.py
This program can perform Poisioned Advreg and can be run through the following commands:
```
#1way 5%
CUDA_VISIBLE_DEVICES='0' python regular.py --model resnet --factor 1 --epochs 400 --lr 0.05 --seed 1 --dataset cifar10 --backdoor 0 --baseline _none_

#lc 5%
CUDA_VISIBLE_DEVICES='0' python regular.py --model resnet --factor 1 --epochs 400 --lr 0.05 --seed 1 --dataset cifar10 --backdoor 1 --baseline _none_
```

## regular_baseline.py
This program can perform Poisioned Advreg and can be run through the following commands:
```
#1way 5%
CUDA_VISIBLE_DEVICES='0' python regular.py --model resnet --factor 1 --epochs 400 --lr 0.05 --seed 1 --dataset cifar10 --backdoor 0 --baseline _none_

#lc 5%
CUDA_VISIBLE_DEVICES='0' python regular.py --model resnet --factor 1 --epochs 400 --lr 0.05 --seed 1 --dataset cifar10 --backdoor 1 --baseline _none_
```

## run_none_hamp.py
This program can perform NONE + HAMP and can be run through the following commands:
```
# 1way %5
CUDA_VISIBLE_DEVICES='0' python run_none_hamp.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 200 --epoch_num_2 20 --rate 0.05 --backdoor badnets --trigger 1 --entro_rate 0.95 --alpha 0.001

# lc %5
CUDA_VISIBLE_DEVICES='0' python run_none_hamp.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 200 --epoch_num_2 20 --rate 0.05 --backdoor lc --entro_rate 0.95 --alpha 0.001
```

## run_none_reg.py
This program can perform NONE + Advreg and can be run through the following commands:
```
# 1way %5
CUDA_VISIBLE_DEVICES='0' python run_none_reg.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 400 --epoch_num_2 20 --rate 0.05 --backdoor badnets --trigger 1

# lc %5
CUDA_VISIBLE_DEVICES='0' python run_none_reg.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 400 --epoch_num_2 20 --rate 0.05 --backdoor lc
```

## run_none.py
This program can perform NONE + RC/ES and can be run through the following commands:
```
#ES lc %5
CUDA_VISIBLE_DEVICES='0' python run_none.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 10 --epoch_num_2 1 --backdoor lc --rate 0.05

#ES 1way %5
CUDA_VISIBLE_DEVICES='0' python run_none.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 10 --epoch_num_2 1 --rate 0.05 --trigger 1

#RC lc %5
CUDA_VISIBLE_DEVICES='0' python run_none.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 200 --epoch_num_2 200 --backdoor lc --rate 0.05 --padding 48

#RC 1way %5
CUDA_VISIBLE_DEVICES='0' python run_none.py --dataset cifar10 --arch resnet18 --poison_type single_target --none_lr 1e-4 --max_reset_fraction 0.03 --epoch_num_1 200 --epoch_num_2 200 --rate 0.05 --trigger 1 --padding 48
```