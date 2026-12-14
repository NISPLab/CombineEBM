# Evasion-Backdoor - ABL + SAT / TRADES / MART

Code for Combination: ABL + none / SAT / TRADES / MART

ABL for Backdoor Defense and SAT / TRADES / MART for Adversarial Training (AT)

Isolated poisoned data and adv_samples of Clean-Label backdoor can be downloaded from the [Dropbox](https://www.dropbox.com/scl/fo/8o4wm2qdvigyjwsf5enii/AKfjgzySiPRH4cTWXEDhjsw?rlkey=m82ukahj9x8ikqu49sdeqk26d&st=t0awwewb&dl=0).



## Quick Start

- As an example, if you want to train an ABL + SAT model with a poisoning method of 1way badnets and a poisoning rate of 20%, it can be run through the following two commands:


```
python backdoor_isolation.py --inject_portion 0.2 --backdoor badnets --badnetsway 1way --borilabel -1 --btarlabel 0
python backdoor_unlearning_AT.py --inject_portion 0.2 --backdoor badnets --badnetsway 1way --borilabel -1 --btarlabel 0 --Defense AT
```

- Or if you want to train an ABL + TRADES model with a poisoning method of Clean-Label and a poisoning rate of 10%, it can be run through the following two commands:


```
python backdoor_isolation.py --inject_portion 0.1 --backdoor lc
python backdoor_unlearning_AT.py --inject_portion 0.1 --backdoor lc --Defense TRADES
```



## Isolate Poisoned Data

- **This step can be skipped** since we have already isolated poisoned data, the data is kept in ```./isolation_data ``` and the models are kept in ```./save ``` 
- Run ```./backdoor_isolation.py``` to get backdoored models and isolation data.


```
# For Badnets-1way, poison_rate 20%, from all(orilabel -1) to class 0(tarlabel 0)
python backdoor_isolation.py --inject_portion 0.2 --backdoor badnets --badnetsway 1way --borilabel -1 --btarlabel 0
 
# For Clean-Label, poison_rate 10%
python backdoor_isolation.py --inject_portion 0.1 --backdoor lc
```



## Model Training and Backdoor Unlearning

- Run ```./backdoor_unlearning_AT.py``` to get models after adversarial training and backdoor unlearning.


```
# For Badnets-1way, poison_rate 20%, from all(orilabel -1) to class 0(tarlabel 0)
# No Evasion Defense(none) / SAT / TRADES / MART

python backdoor_unlearning_AT.py --inject_portion 0.2 --backdoor badnets --badnetsway 1way --borilabel -1 --btarlabel 0 --Defense none

python backdoor_unlearning_AT.py --inject_portion 0.2 --backdoor badnets --badnetsway 1way --borilabel -1 --btarlabel 0 --Defense AT

python backdoor_unlearning_AT.py --inject_portion 0.2 --backdoor badnets --badnetsway 1way --borilabel -1 --btarlabel 0 --Defense TRADES

python backdoor_unlearning_AT.py --inject_portion 0.2 --backdoor badnets --badnetsway 1way --borilabel -1 --btarlabel 0 --Defense MART

# For Clean-Label, poison_rate 10%
# No Evasion Defense(none) / SAT / TRADES / MART

python backdoor_unlearning_AT.py --inject_portion 0.1 --backdoor lc --Defense none

python backdoor_unlearning_AT.py --inject_portion 0.1 --backdoor lc --Defense AT

python backdoor_unlearning_AT.py --inject_portion 0.1 --backdoor lc --Defense TRADES

python backdoor_unlearning_AT.py --inject_portion 0.1 --backdoor lc --Defense MART
```



