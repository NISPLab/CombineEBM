# Backdoor-MIA - ABL + Advreg/HAMP/RC/EarlyStop

Code for Combination: ABL + Advreg/HAMP/RC/EarlyStop

ABL for Backdoor Defense and Advreg/HAMP/RC/EarlyStop for MIA Defense

Isolated poisoned data and adv_samples of Clean-Label backdoor can be downloaded from the [Dropbox](https://www.dropbox.com/scl/fo/8o4wm2qdvigyjwsf5enii/AKfjgzySiPRH4cTWXEDhjsw?rlkey=m82ukahj9x8ikqu49sdeqk26d&st=t0awwewb&dl=0).


## Quick Start

- As an example, if you want to train an ABL + Advreg model with a poisoning method of 1way badnets and a poisoning rate of 20%, it can be run through the following two commands:


```
python backdoor_isolation_0.9.py --inject_portion 0.2 --backdoor badnets --badnetsway 1way --borilabel -1 --btarlabel 0
python backdoor_unlearning_advreg.py --inject_portion 0.2 --backdoor badnets --badnetsway 1way --borilabel -1 --btarlabel 0
```

- Or if you want to train an ABL + HAMP model with a poisoning method of Clean-Label and a poisoning rate of 10%, it can be run through the following two commands:


```
python backdoor_isolation.py --inject_portion 0.1 --backdoor lc
python backdoor_unlearning_HAMP.py --inject_portion 0.1 --backdoor lc
```



## Isolate Poisoned Data

- **This step can be skipped** since we have already isolated poisoned data, the data is kept in ```./isolation_data ``` and the models are kept in ```./save ``` and ```./save0.9 ``` 
- Run ```./backdoor_isolation_0.9.py``` to get backdoored models and isolation data for **ABL + Advreg.** 


```
# For Badnets-1way, poison_rate 20%, from all(orilabel -1) to class 0(tarlabel 0)
python backdoor_isolation_0.9.py --inject_portion 0.2 --backdoor badnets --badnetsway 1way --borilabel -1 --btarlabel 0
 
# For Clean-Label, poison_rate 10%
python backdoor_isolation_0.9.py --inject_portion 0.1 --backdoor lc
```

- Run ```./backdoor_isolation.py``` to get backdoored models and isolation data **for ABL + HAMP/RC/EarlyStop**.


```
# For Badnets-1way, poison_rate 20%, from all(orilabel -1) to class 0(tarlabel 0)
python backdoor_isolation.py --inject_portion 0.2 --backdoor badnets --badnetsway 1way --borilabel -1 --btarlabel 0
 
# For Clean-Label, poison_rate 10%
python backdoor_isolation.py --inject_portion 0.1 --backdoor lc
```



## Model Training and Backdoor Unlearning

- Run ```./backdoor_unlearning_advreg.py``` to get **ABL + Advreg** models after Advreg training and backdoor-unlearning.


```
# For Badnets-1way, poison_rate 20%, from all(orilabel -1) to class 0(tarlabel 0)
python backdoor_unlearning_advreg.py --inject_portion 0.2 --backdoor badnets --badnetsway 1way --borilabel -1 --btarlabel 0

# For Clean-Label, poison_rate 10%
python backdoor_unlearning_advreg.py --inject_portion 0.1 --backdoor lc
```



- Run ```./backdoor_unlearning_HAMP.py``` to get **ABL + HAMP** models after HAMP training and backdoor-unlearning.


```
# For Badnets-1way, poison_rate 20%, from all(orilabel -1) to class 0(tarlabel 0)
python backdoor_unlearning_HAMP.py --inject_portion 0.2 --backdoor badnets --badnetsway 1way --borilabel -1 --btarlabel 0

# For Clean-Label, poison_rate 10%
python backdoor_unlearning_HAMP.py --inject_portion 0.1 --backdoor lc
```



- Run ```./backdoor_unlearning_AT.py``` to get **ABL + RC** models after training and backdoor-unlearning, size of padding is same as it in the paper.


```
# For Badnets-1way, poison_rate 20%, from all(orilabel -1) to class 0(tarlabel 0)
python backdoor_unlearning_AT.py --inject_portion 0.2 --backdoor badnets --badnetsway 1way --borilabel -1 --btarlabel 0 --Defense none --padding 23

# For Clean-Label, poison_rate 10%
python backdoor_unlearning_AT.py --inject_portion 0.1 --backdoor lc --Defense none --padding 23
```



- Run ```./backdoor_unlearning_AT.py``` to get **ABL + EarlyStop** models after backdoor-unlearning.


```
# For Badnets-1way, poison_rate 20%, from all(orilabel -1) to class 0(tarlabel 0)
python backdoor_unlearning_AT.py --inject_portion 0.2 --backdoor badnets --badnetsway 1way --borilabel -1 --btarlabel 0 --Defense none --finetuning_epochs 0

# For Clean-Label, poison_rate 10%
python backdoor_unlearning_AT.py --inject_portion 0.1 --backdoor lc --Defense none --finetuning_epochs 0
```



