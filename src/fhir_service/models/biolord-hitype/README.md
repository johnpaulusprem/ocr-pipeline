---
tags:
- setfit
- sentence-transformers
- text-classification
- generated_from_setfit_trainer
widget:
- text: Short Stay lab investigations allergy
- text: Dexona
- text: Sarotena Domperidone Metoclopramide Paroxetine Olmy
- text: Max Hospital Transient Ischemic Attack CCU
- text: Losartan
metrics:
- accuracy
pipeline_tag: text-classification
library_name: setfit
inference: true
base_model: FremyCompany/BioLORD-2023
model-index:
- name: SetFit with FremyCompany/BioLORD-2023
  results:
  - task:
      type: text-classification
      name: Text Classification
    dataset:
      name: Unknown
      type: unknown
      split: test
    metrics:
    - type: accuracy
      value: 0.8482758620689655
      name: Accuracy
---

# SetFit with FremyCompany/BioLORD-2023

This is a [SetFit](https://github.com/huggingface/setfit) model that can be used for Text Classification. This SetFit model uses [FremyCompany/BioLORD-2023](https://huggingface.co/FremyCompany/BioLORD-2023) as the Sentence Transformer embedding model. A [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) instance is used for classification.

The model has been trained using an efficient few-shot learning technique that involves:

1. Fine-tuning a [Sentence Transformer](https://www.sbert.net) with contrastive learning.
2. Training a classification head with features from the fine-tuned Sentence Transformer.

## Model Details

### Model Description
- **Model Type:** SetFit
- **Sentence Transformer body:** [FremyCompany/BioLORD-2023](https://huggingface.co/FremyCompany/BioLORD-2023)
- **Classification head:** a [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) instance
- **Maximum Sequence Length:** 128 tokens
- **Number of Classes:** 7 classes
<!-- - **Training Dataset:** [Unknown](https://huggingface.co/datasets/unknown) -->
<!-- - **Language:** Unknown -->
<!-- - **License:** Unknown -->

### Model Sources

- **Repository:** [SetFit on GitHub](https://github.com/huggingface/setfit)
- **Paper:** [Efficient Few-Shot Learning Without Prompts](https://arxiv.org/abs/2209.11055)
- **Blogpost:** [SetFit: Efficient Few-Shot Learning Without Prompts](https://huggingface.co/blog/setfit)

### Model Labels
| Label                  | Examples                                                                                                                                                                                                             |
|:-----------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| OP Consultation        | <ul><li>'heartburn constipation cyanosis'</li><li>'vesicular breath sounds body weight previous episodes OP Registration'</li><li>'provisional diagnosis'</li></ul>                                                  |
| Immunization Record    | <ul><li>'catch up IM intramuscular multi-dose vial'</li><li>'TT Tdap Typhoid ASHA'</li><li>'catch up vaccination SC ASHA worker'</li></ul>                                                                           |
| Discharge Summary      | <ul><li>'respiratory system Narayana Hrudayalaya PA pre-operative'</li><li>'MICU Ureteric Calculus Manipal Hospitals Emergency Room improved'</li><li>'Ligament Injury presenting complaint complications'</li></ul> |
| Health Document Record | <ul><li>'advised rest free from communicable disease Health ID number for tertiary care fit to resume duty'</li><li>'place of birth health professional registry certificate of birth'</li><li>'EHR'</li></ul>       |
| Wellness Record        | <ul><li>'dental screening water intake basic health package'</li><li>'periodic medical examination'</li><li>'pre-employment check'</li></ul>                                                                         |
| Prescription           | <ul><li>'Phenytoin'</li><li>'Singulair'</li><li>'Azicip'</li></ul>                                                                                                                                                   |
| Diagnostic Report      | <ul><li>'Lab No'</li><li>'Heterogeneous Estimated GFR CONTRAST U/L Units'</li><li>'PROTOCOL Urine Culture g/L'</li></ul>                                                                                             |

## Evaluation

### Metrics
| Label   | Accuracy |
|:--------|:---------|
| **all** | 0.8483   |

## Uses

### Direct Use for Inference

First install the SetFit library:

```bash
pip install setfit
```

Then you can load this model and run inference.

```python
from setfit import SetFitModel

# Download from the 🤗 Hub
model = SetFitModel.from_pretrained("setfit_model_id")
# Run inference
preds = model("Dexona")
```

<!--
### Downstream Use

*List how someone could finetune this model on their own dataset.*
-->

<!--
### Out-of-Scope Use

*List how the model may foreseeably be misused and address what users ought not to do with the model.*
-->

<!--
## Bias, Risks and Limitations

*What are the known or foreseeable issues stemming from this model? You could also flag here known failure cases or weaknesses of the model.*
-->

<!--
### Recommendations

*What are recommendations with respect to the foreseeable issues? For example, filtering explicit content.*
-->

## Training Details

### Training Set Metrics
| Training set | Min | Median | Max |
|:-------------|:----|:-------|:----|
| Word count   | 1   | 4.5280 | 16  |

| Label                  | Training Sample Count |
|:-----------------------|:----------------------|
| Diagnostic Report      | 188                   |
| Discharge Summary      | 185                   |
| Health Document Record | 181                   |
| Immunization Record    | 186                   |
| OP Consultation        | 191                   |
| Prescription           | 185                   |
| Wellness Record        | 187                   |

### Training Hyperparameters
- batch_size: (16, 16)
- num_epochs: (1, 1)
- max_steps: -1
- sampling_strategy: oversampling
- num_iterations: 20
- body_learning_rate: (2e-05, 2e-05)
- head_learning_rate: 2e-05
- loss: CosineSimilarityLoss
- distance_metric: cosine_distance
- margin: 0.25
- end_to_end: False
- use_amp: False
- warmup_proportion: 0.1
- l2_weight: 0.01
- seed: 42
- eval_max_steps: -1
- load_best_model_at_end: False

### Training Results
| Epoch  | Step | Training Loss | Validation Loss |
|:------:|:----:|:-------------:|:---------------:|
| 0.0003 | 1    | 0.4689        | -               |
| 0.0153 | 50   | 0.3647        | -               |
| 0.0307 | 100  | 0.2542        | -               |
| 0.0460 | 150  | 0.1927        | -               |
| 0.0614 | 200  | 0.1592        | -               |
| 0.0767 | 250  | 0.1257        | -               |
| 0.0921 | 300  | 0.1082        | -               |
| 0.1074 | 350  | 0.0914        | -               |
| 0.1228 | 400  | 0.079         | -               |
| 0.1381 | 450  | 0.0696        | -               |
| 0.1535 | 500  | 0.0468        | -               |
| 0.1688 | 550  | 0.0337        | -               |
| 0.1842 | 600  | 0.0282        | -               |
| 0.1995 | 650  | 0.025         | -               |
| 0.2149 | 700  | 0.0174        | -               |
| 0.2302 | 750  | 0.0144        | -               |
| 0.2455 | 800  | 0.0119        | -               |
| 0.2609 | 850  | 0.0098        | -               |
| 0.2762 | 900  | 0.01          | -               |
| 0.2916 | 950  | 0.0082        | -               |
| 0.3069 | 1000 | 0.0054        | -               |
| 0.3223 | 1050 | 0.0061        | -               |
| 0.3376 | 1100 | 0.0066        | -               |
| 0.3530 | 1150 | 0.0107        | -               |
| 0.3683 | 1200 | 0.0054        | -               |
| 0.3837 | 1250 | 0.0029        | -               |
| 0.3990 | 1300 | 0.0042        | -               |
| 0.4144 | 1350 | 0.0083        | -               |
| 0.4297 | 1400 | 0.0029        | -               |
| 0.4451 | 1450 | 0.0029        | -               |
| 0.4604 | 1500 | 0.0016        | -               |
| 0.4758 | 1550 | 0.0046        | -               |
| 0.4911 | 1600 | 0.0049        | -               |
| 0.5064 | 1650 | 0.004         | -               |
| 0.5218 | 1700 | 0.0042        | -               |
| 0.5371 | 1750 | 0.0035        | -               |
| 0.5525 | 1800 | 0.0035        | -               |
| 0.5678 | 1850 | 0.0019        | -               |
| 0.5832 | 1900 | 0.0016        | -               |
| 0.5985 | 1950 | 0.0028        | -               |
| 0.6139 | 2000 | 0.0052        | -               |
| 0.6292 | 2050 | 0.004         | -               |
| 0.6446 | 2100 | 0.002         | -               |
| 0.6599 | 2150 | 0.0016        | -               |
| 0.6753 | 2200 | 0.0028        | -               |
| 0.6906 | 2250 | 0.0031        | -               |
| 0.7060 | 2300 | 0.0024        | -               |
| 0.7213 | 2350 | 0.0035        | -               |
| 0.7366 | 2400 | 0.0013        | -               |
| 0.7520 | 2450 | 0.0029        | -               |
| 0.7673 | 2500 | 0.0047        | -               |
| 0.7827 | 2550 | 0.0041        | -               |
| 0.7980 | 2600 | 0.0033        | -               |
| 0.8134 | 2650 | 0.0026        | -               |
| 0.8287 | 2700 | 0.0037        | -               |
| 0.8441 | 2750 | 0.0036        | -               |
| 0.8594 | 2800 | 0.0022        | -               |
| 0.8748 | 2850 | 0.0018        | -               |
| 0.8901 | 2900 | 0.0023        | -               |
| 0.9055 | 2950 | 0.0029        | -               |
| 0.9208 | 3000 | 0.0016        | -               |
| 0.9362 | 3050 | 0.0025        | -               |
| 0.9515 | 3100 | 0.0032        | -               |
| 0.9669 | 3150 | 0.0032        | -               |
| 0.9822 | 3200 | 0.0032        | -               |
| 0.9975 | 3250 | 0.0019        | -               |

### Framework Versions
- Python: 3.12.13
- SetFit: 1.1.3
- Sentence Transformers: 5.3.0
- Transformers: 4.57.6
- PyTorch: 2.10.0
- Datasets: 4.7.0
- Tokenizers: 0.22.2

## Citation

### BibTeX
```bibtex
@article{https://doi.org/10.48550/arxiv.2209.11055,
    doi = {10.48550/ARXIV.2209.11055},
    url = {https://arxiv.org/abs/2209.11055},
    author = {Tunstall, Lewis and Reimers, Nils and Jo, Unso Eun Seo and Bates, Luke and Korat, Daniel and Wasserblat, Moshe and Pereg, Oren},
    keywords = {Computation and Language (cs.CL), FOS: Computer and information sciences, FOS: Computer and information sciences},
    title = {Efficient Few-Shot Learning Without Prompts},
    publisher = {arXiv},
    year = {2022},
    copyright = {Creative Commons Attribution 4.0 International}
}
```

<!--
## Glossary

*Clearly define terms in order to be accessible across audiences.*
-->

<!--
## Model Card Authors

*Lists the people who create the model card, providing recognition and accountability for the detailed work that goes into its construction.*
-->

<!--
## Model Card Contact

*Provides a way for people who have updates to the Model Card, suggestions, or questions, to contact the Model Card authors.*
-->