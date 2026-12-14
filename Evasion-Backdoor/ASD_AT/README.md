# Evasion-Backdoor - ASD + SAT/TRADES/MART

Code for Combination: ASD + none/SAT/TRADES/MART

ASD for Backdoor Defense and SAT/TRADES/MART for Adversarial Training (AT)

Adv_samples of Clean-Label backdoor can be downloaded from the [Dropbox](https://www.dropbox.com/scl/fo/8o4wm2qdvigyjwsf5enii/AKfjgzySiPRH4cTWXEDhjsw?rlkey=m82ukahj9x8ikqu49sdeqk26d&st=t0awwewb&dl=0).


## Training the model

- Run ```./ASD.py``` to get ASD models with adversarial training (or ASD only).


```
# For Badnets-3way, poison_rate 0.5%, from all(orilabel -1) to class 0(tarlabel 0)
# No Evasion Defense(none) / SAT / TRADES / MART

python ASD.py --config config/baseline_asd.yaml --resume False --Defense none --backdoor badnets --inject_portion 0.005 --badnetsway 3way --borilabel -1 --btarlabel 0 --gpu 0

python ASD.py --config config/baseline_asd.yaml --resume False --Defense AT --backdoor badnets --inject_portion 0.005 --badnetsway 3way --borilabel -1 --btarlabel 0 --gpu 0

python ASD.py --config config/baseline_asd.yaml --resume False --Defense TRADES --backdoor badnets --inject_portion 0.005 --badnetsway 3way --borilabel -1 --btarlabel 0 --gpu 0

python ASD.py --config config/baseline_asd.yaml --resume False --Defense MART --backdoor badnets --inject_portion 0.005 --badnetsway 3way --borilabel -1 --btarlabel 0 --gpu 0


# For Clean-Label, poison_rate 5%
# No Evasion Defense(none) / SAT / TRADES / MART

python ASD.py --config config/baseline_asd.yaml --resume False --Defense none --backdoor lc --inject_portion 0.05 --gpu 0 

python ASD.py --config config/baseline_asd.yaml --resume False --Defense AT --backdoor lc --inject_portion 0.05 --gpu 0 

python ASD.py --config config/baseline_asd.yaml --resume False --Defense TRADES --backdoor lc --inject_portion 0.05 --gpu 0 

python ASD.py --config config/baseline_asd.yaml --resume False --Defense MART --backdoor lc --inject_portion 0.05 --gpu 0 
```

- More settings about ASD can be modified in ```./config/baseline_asd.yaml``` 

