## This repository contains reproducing DiT class-conditioned image generation experiments from TaylorSeer paper

### Links
- [taylorseer paper](https://arxiv.org/pdf/2503.06923)
- [taylorseer repo](https://github.com/Shenyi-Z/TaylorSeer)
- [guided-diffusion](https://github.com/openai/guided-diffusion/tree/main/evaluations)(used for evaluation)

### Setup
(prerequisites: installed python, gpu, I've used A100, it took around 10 hours)

1. **Lets first sample images**

    ```bash
    cd TaylorSeer-DiT-Experiments
    python3 -m venv sampling_venv
    source sampling_venv/bin/activate
    pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126 -y
    pip3 install flash-attention accelerate diffusers timm
    ### if you'll run notebooks
    pip3 install ipykernel
    python3 -m ipykernel install --user --name sampling_venv
    python3 download.py
    ```
    Then run notebook `run_sampling.ipynb` or run script `run_sampling.sh`

2. **Second, lets evaluate the results**

    ```bash
    ### deactivate previous venv
    deactivate
    wget -P evaluation_data https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz 
    python3 -m venv evaluation_venv
    source evaluation_venv/bin/activate
    pip3 install -r eval_requirements.txt
    ### if you'll run notebooks
    pip3 install ipykernel
    python3 -m ipykernel install --user --name evaluation_venv
    ```
    Then run notebook `run_evaluation.ipynb` or run script `run_evaluation.sh`

### Reproduced results
**Original paper results:**
![](image.png)

**Reproduced Results:**
| TaylorSeer Experiment | Inception Score | FID   | sFID  | Precision | Recall |
|------------|-----------------|-------|-------|-----------|--------|
| (N=3, O=3)      | 236.8070        | 2.3596 | 4.6749 | 0.8068    | 0.5954 |
| (N=4, O=4)     | 233.9141        | 2.5131 | 5.1664 | 0.8037    | 0.5928 |
| (N=5, O=3)      | 230.3788        | 2.6644 | 5.3476 | 0.7978    | 0.5876 |
