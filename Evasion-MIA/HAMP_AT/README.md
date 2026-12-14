# Evasion-MIA - HAMP + SAT/TRADES/MART

Code for Combination: HAMP + none/SAT/TRADES/MART

HAMP for MIA Defense and SAT/TRADES/MART for Adversarial Training (AT)



## Training the model

- Run ```./cifar-train-hamp-at-resnet18.py``` to get models in **Cifar10 Dataset** and **ResNet18**.


```
# For HAMP itself
python cifar-train-hamp-at-resnet18.py --gpu 0 --Denfense_way none --train_size 25000 --entropy_percentile 0.95 --entropy_penalty 1 --alpha 0.001 --distill_lr 0.5

# For HAMP + SAT
python cifar-train-hamp-at-resnet18.py --gpu 0 --Denfense_way AT --train_size 25000 --entropy_percentile 0.95 --entropy_penalty 1 --alpha 0.001 --distill_lr 0.5

# For HAMP + TRADES
python cifar-train-hamp-at-resnet18.py --gpu 0 --Denfense_way TRADES --train_size 25000 --entropy_percentile 0.95 --entropy_penalty 1 --alpha 0.001 --distill_lr 0.5

# For HAMP + MART
python cifar-train-hamp-at-resnet18.py --gpu 0 --Denfense_way MART --train_size 25000 --entropy_percentile 0.95 --entropy_penalty 1 --alpha 0.001 --distill_lr 0.5
```



