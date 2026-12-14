# Spectral-AT
Code for Combination: Spectral + ST/SAT/TRADES/MART and poisioned ST/SAT/TRADES/MART

If you want to train a ST model with a poisoning method of 3way badnets and a poisoning rate of 0.4%,  it can be run through the following commands:
```
CUDA_VISIBLE_DEVICES='0' python backdoor_st.py --model resnet --depth 18 --dataset CIFAR10 --backdoor 0 --trigger 3 --gpu 1 --poi_rate 0.004
```

If you want to train a Spectral+SAT model with a poisoning method of lc and a poisoning rate of 0.128%, then you can proceed as follows:

Firstly, generate the poisioned data, modify the function `main` in the spectral_sig_lc_genarator.py as follows:

```python
def main():
    dataset1 = Cifar10(mode='train',poi_rate=0.00128)
    dataset1.__save_advimg__(attr="train")
```
Then, execute the program:
```
python spectral_sig_lc_genarator.py
```
Copy the original CIFAR10 `testbatch` file into the folder `./lc_modified_images`, then modify the `config.json` in the folder `./spectral_sig` as follows:
```
{
    "model": {
        "per_im_std": false,
        "filters": [16, 16, 32, 64],
        "output_dir": "" #the output path
    },
  
    "training": {
        "tf_random_seed": 85123,
        "np_random_seed": 19233,
        "max_num_training_steps": 50000,
        "num_output_steps": 100,
        "num_summary_steps": 100,
        "num_eval_steps": 500,
        "num_checkpoint_steps": 500,
        "batch_size": 128,
        "step_size_schedule": [[0, 0.1], [30000, 0.01], [60000, 0.001]],
        "momentum": 0.9,
        "weight_decay": 0.0002,
        "eval_during_training": true,
        "num_examples": 25000
    },
  
    "eval": {
        "num_eval_examples": 10000,
        "batch_size": 1000
    },
  
    "data": {
        "dataset": "CIFAR10",
        "cifar10_path": "", #the dataset path
        "poison_method": "pixel",
        "poison_eps": 250,
        "clean_label": 9,
        "target_label": 0,
        "position": [11,16],
        "color": [101, 0, 25],
        "percentile": 99.808  # 100 * (1 - 0.00128 * 1.5)
    }
}
```
Then, configure conda environment through the `tf.yml` file. 

Afterwards, excute the following commands:
```
python train_and_compute_corr.py
```
Find the cleaned_data.npz file from the output folder, rename it to spectral_lc_cleaned_data.npz, and place it in the spectral_clean_dataset folder, 

Change your conda environment back to CombineEBM.

Finally, you can get the desired model by executing the following commands:
```
CUDA_VISIBLE_DEVICES='0' python at.py --model resnet --depth 18 --method madry --backdoor 1
```
## backdoor_st.py
This program can perform poisioned standard training and can be run through the following commands:
```
#3way 0.4%
CUDA_VISIBLE_DEVICES='0' python backdoor_st.py --model resnet --depth 18 --dataset CIFAR10 --backdoor 0 --gpu 1 --poi_rate 0.004 --trigger 3

#lc 0.128%
CUDA_VISIBLE_DEVICES='0' python backdoor_st.py --model resnet --depth 18 --dataset CIFAR10 --backdoor 1 --gpu 1 --poi_rate 0.00128
```
## backdoor_at.py
This program can perform poisioned SAT/TRADES/MART and can be run through the following commands:
```
#3way 0.4%
CUDA_VISIBLE_DEVICES='0' python backdoor_at.py --model resnet --depth 18 --dataset CIFAR10 --backdoor badnets --gpu 1 --poi_rate 0.004 --trigger 3 --method madry

CUDA_VISIBLE_DEVICES='0' python backdoor_at.py --model resnet --depth 18 --dataset CIFAR10 --backdoor badnets --gpu 1 --poi_rate 0.004 --trigger 3 --method mart

CUDA_VISIBLE_DEVICES='0' python backdoor_at.py --model resnet --depth 18 --dataset CIFAR10 --backdoor badnets --gpu 1 --poi_rate 0.004 --trigger 3 --method trades

#lc 0.128%
CUDA_VISIBLE_DEVICES='0' python backdoor_at.py --model resnet --depth 18 --dataset CIFAR10 --backdoor lc --gpu 1 --poi_rate 0.00128 --method madry

CUDA_VISIBLE_DEVICES='0' python backdoor_at.py --model resnet --depth 18 --dataset CIFAR10 --backdoor lc --gpu 1 --poi_rate 0.00128 --method mart

CUDA_VISIBLE_DEVICES='0' python backdoor_at.py --model resnet --depth 18 --dataset CIFAR10 --backdoor lc --gpu 1 --poi_rate 0.00128  --method trades
```
# Spectral
Before executing the spectral signature scheme, you need to generate a poisoning data set. The program to generate the poisoning data set is placed in the following two files.
## spectral_sig_badnets_generator.py
This program can generate badnets poisioned train dataset and can be run through the following commands:
```
python spectral_sig_badnets_generator.py
```
## spectral_sig_lc_generator.py
This program can generate LC poisioned train dataset and can be run through the following commands:
```
python spectral_sig_lc_generator.py
```
Then modify the config.json file in the ./spectral_sig folder, set the corresponding data set path and scale, and run the following program to execute the spectral solution: (The running environment required for this program is different from others, the configuration is listed in the tf.yml file)
## train_and_compute_corr.py
This program can get the cleaned dataset and can be run through the following commands:
```
python train_and_compute_corr.py
```
Afterwards, just replace the files in the ./spectral_clean_dataset folder with the filtered clean data set. The files in ./spectral_clean_dataset are pre-filtered data(You need to download them from this [link](https://www.dropbox.com/scl/fo/8o4wm2qdvigyjwsf5enii/AKfjgzySiPRH4cTWXEDhjsw?rlkey=m82ukahj9x8ikqu49sdeqk26d&st=fux22ps4&dl=0), the experiment settings corresponding to the pre-filtered data are configured as a 3-way backdoor with a poisoning rate of 0.004 and an LC backdoor with a poisoning rate of 0.00128.).
## spectral_st.py
This program can perform Spectral + ST and can be run through the following commands:
```
#lc
CUDA_VISIBLE_DEVICES='0' python spectral_st.py --model resnet --depth 18 --method 1 --padding 4 --dataset CIFAR10
#badnets
CUDA_VISIBLE_DEVICES='0' python spectral_st.py --model resnet --depth 18 --method 0 --padding 4 --dataset CIFAR10
```
## spectral_at.py
This program can perform Spectral + SAT/TRADES/MART and can be run through the following commands:
```
#badnets
CUDA_VISIBLE_DEVICES='0' python at.py --model resnet --depth 18 --method madry --backdoor 0

CUDA_VISIBLE_DEVICES='0' python at.py --model resnet --depth 18 --method trades --backdoor 0

CUDA_VISIBLE_DEVICES='0' python at.py --model resnet --depth 18 --method mart --backdoor 0

#lc
CUDA_VISIBLE_DEVICES='0' python at.py --model resnet --depth 18 --method madry --backdoor 1

CUDA_VISIBLE_DEVICES='0' python at.py --model resnet --depth 18 --method trades --backdoor 1

CUDA_VISIBLE_DEVICES='0' python at.py --model resnet --depth 18 --method mart --backdoor 1
```