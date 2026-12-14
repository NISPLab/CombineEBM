# Backdoor-MIA - ASD + Advreg/HAMP/RC/EarlyStop

Code for Combination: ASD + Advreg/HAMP/RC/EarlyStop

ASD for Backdoor Defense and Advreg/HAMP/RC/EarlyStop for MIA Defense

Adv_samples of Clean-Label backdoor can be downloaded from the [Dropbox](https://www.dropbox.com/scl/fo/8o4wm2qdvigyjwsf5enii/AKfjgzySiPRH4cTWXEDhjsw?rlkey=m82ukahj9x8ikqu49sdeqk26d&st=t0awwewb&dl=0).



## Training the model

- Run ```./ASDadvreg.py``` to get **ASD + Advreg** models.


```
# For Badnets-3way, poison_rate 0.5%, from all(orilabel -1) to class 0(tarlabel 0)
python ASDadvreg.py --config config/baseline_asd.yaml --resume False --backdoor badnets --inject_portion 0.005 --badnetsway 3way --borilabel -1 --btarlabel 0  --gpu 0

# For Clean-Label, poison_rate 5%
python ASDadvreg.py --config config/baseline_asd.yaml --resume False --backdoor lc --inject_portion 0.05 --gpu 0 
```



- Run ```./ASDhamp.py``` to get **ASD + HAMP** models.


```
# For Badnets-3way, poison_rate 0.5%, from all(orilabel -1) to class 0(tarlabel 0)
python ASDhamp.py --config config/baseline_asd.yaml --resume False --Defense none  --backdoor badnets --inject_portion 0.005 --badnetsway 3way --borilabel -1 --btarlabel 0  --gpu 0

# For Clean-Label, poison_rate 5%
python ASDhamp.py --config config/baseline_asd.yaml --resume False --Defense none  --backdoor lc --inject_portion 0.05 --gpu 0 
```



- Run ```./ASD.py``` to get **ASD + RC** models, size of padding is same as it in the paper.


```
# For Badnets-3way, poison_rate 0.5%, from all(orilabel -1) to class 0(tarlabel 0)
python ASD.py --config config/baseline_asd.yaml --resume False --Defense none --backdoor badnets --inject_portion 0.005 --badnetsway 3way --borilabel -1 --btarlabel 0 --padding 35 --gpu 0

# For Clean-Label, poison_rate 5%
python ASD.py --config config/baseline_asd.yaml --resume False --Defense none --backdoor lc --inject_portion 0.05 --padding 35 --gpu 0 
```



- Run ```./ASD.py``` to get **ASD + ES** models, same as ASD + none(in Evasion-Backdoor).


```
# For Badnets-3way, poison_rate 0.5%, from all(orilabel -1) to class 0(tarlabel 0)
python ASD.py --config config/baseline_asd.yaml --resume False --Defense none --backdoor badnets --inject_portion 0.005 --badnetsway 3way --borilabel -1 --btarlabel 0 --gpu 0

# For Clean-Label, poison_rate 5%
python ASD.py --config config/baseline_asd.yaml --resume False --Defense none --backdoor lc --inject_portion 0.05 --gpu 0 
```

- More settings about ASD can be modified in ```./config/baseline_asd.yaml``` 

